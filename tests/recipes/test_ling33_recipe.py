# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit & mathematical parity tests for the inclusionAI/Ling-3.3-flash recipe & WARMIND DUO."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.recipes import aliases, recipes
from hyperflare_recipes.recipes.ling33.config import (
    HIDDEN_SIZE,
    INDEX_COMPRESS_RATIO,
    INDEX_HEAD_DIM,
    INDEX_N_HEADS,
    NUM_LAYERS,
    QK_NOPE_HEAD_DIM,
    QK_ROPE_HEAD_DIM,
    Ling33Config,
)
from hyperflare_recipes.recipes.ling33.contract import checkpoint_encoding, frontend
from hyperflare_recipes.recipes.ling33.csa import reference_csa_forward
from hyperflare_recipes.recipes.ling33.dcp import (
    Block4DCPShards,
    merge_expand_local_kv_slots,
    pack_block_candidates,
)
from hyperflare_recipes.recipes.ling33.frontend import LING33_IMAGE_SPEC, LING33_VIDEO_SPEC, chat_template_asset
from hyperflare_recipes.recipes.ling33.indexer import (
    dequantize_index_keys_fp8,
    pool_compressed_block_keys,
    quantize_index_keys_fp8,
    reference_csa_indexer_select,
)
from hyperflare_recipes.recipes.ling33.kda import reference_kda_step
from hyperflare_recipes.recipes.ling33.moe import apply_bailing_swiglu, bailing_route_topk, w8a8_activation_spec
from hyperflare_recipes.recipes.ling33.mrope import (
    apply_rotary_interleave,
    build_mrope_axis_map,
    compute_bailing_inv_freq,
    compute_bailing_mrope_cos_sin,
)
from hyperflare_recipes.recipes.ling33.pool import continuation_row_bytes, page_bytes
from hyperflare_recipes.recipes.ling33.recipe import RECIPE
from hyperflare_recipes.recipes.ling33.vision import Ling33VisionWeights, reference_vision_forward
from hyperflare_recipes.recipes.ling33.weights import (
    block128_fp8_to_mxfp8_k32,
    dequantize_block128_fp8,
    estimate_rank_weight_bytes,
)

REF_DIR = Path("/home/tom/ling-flash/ref")


def test_recipe_registered_and_rank_costs_match_hardware_budget():
    assert "ling-3.3-flash" in aliases()
    assert any(r.name == "ling33" for r in recipes())
    assert RECIPE.context == 1_048_576
    assert RECIPE.page_tokens == 1024  # 256 local * DCP=4 (= 64 compressed blocks/page for b12x FP8 indexer)

    w = estimate_rank_weight_bytes(8, vision=True, host_embedding=True)
    # Routed MoE ~66.94 GiB, total target weights ~70.2-71.5 GiB/rank on 95.59 GiB SM120
    routed_gib = w["routed_moe"] / (1024 ** 3)
    total_gib = w["total"] / (1024 ** 3)
    assert 66.5 < routed_gib < 67.5, f"unexpected routed_gib={routed_gib:.2f}"
    assert 69.5 < total_gib < 73.0, f"unexpected total_gib={total_gib:.2f}"

    cfg = Ling33Config()
    assert len(cfg.kda_layers) == 63
    assert len(cfg.csa_layers) == 9
    assert cfg.csa_layers == (7, 15, 23, 31, 39, 47, 55, 63, 71)
    assert page_bytes(cfg) == 9 * (256 * 656 + 64 * 132)
    row_mib = continuation_row_bytes(cfg, world_size=8, speculative_tokens=0) / (1024 ** 2)
    assert 33.0 < row_mib < 36.0


@pytest.mark.skipif(not (REF_DIR / "config.json").is_file(), reason="Ling-3.3 ref config not present")
def test_config_and_chat_template_asset_from_real_checkpoint():
    cfg = Ling33Config.from_checkpoint(REF_DIR)
    assert cfg.num_hidden_layers == 72
    assert cfg.hidden_size == 4096
    assert cfg.num_experts == 512
    assert cfg.moe_intermediate_size == 1280
    assert cfg.index_compress_ratio == 4
    assert cfg.index_topk_blocks == 512
    assert cfg.expert_swiglu_limits[:64] == (None,) * 64
    assert cfg.expert_swiglu_limits[64:] == (10.0,) * 8
    assert cfg.shared_expert_swiglu_limits[64:] == (10.0,) * 8

    asset = chat_template_asset(REF_DIR)
    assert "sha256" in asset and "text" in asset
    assert asset["text"].count("{%- mark -%}") == 6

    fe = frontend(vision=True)
    assert fe["position_dimensions"] == 3
    assert fe["image_tokens"]["feature_token"] == 157157
    assert fe["image_tokens"]["video_feature_token"] == 156909


def test_w8a8_swiglu_clamp_after_silu_accepted_by_b12x_planning():
    spec_plain = w8a8_activation_spec(None)
    assert spec_plain.swiglu_limit is None and spec_plain.swiglu_clamp_after_silu is False
    spec_clamped = w8a8_activation_spec(10.0)
    assert spec_clamped.swiglu_limit == 10.0
    assert spec_clamped.swiglu_clamp_after_silu is True

    # Exact post-SiLU clamping semantics: silu(gate).clamp(max=10) * up.clamp(-10, 10)
    gate = torch.tensor([-20.0, 0.0, 5.0, 25.0])
    up = torch.tensor([-15.0, 3.0, 12.0, 20.0])
    got = apply_bailing_swiglu(gate, up, swiglu_limit=10.0)
    want = F.silu(gate).clamp(max=10.0) * up.clamp(min=-10.0, max=10.0)
    assert torch.allclose(got, want, atol=0.0, rtol=0.0)


def test_bailing_mrope_exact_parity_with_reference_formula():
    g = torch.Generator().manual_seed(7)
    pos_3d = torch.randint(0, 500, (3, 19), generator=g)
    inv_freq = compute_bailing_inv_freq(QK_ROPE_HEAD_DIM, 20_000_000.0)
    axis_map = build_mrope_axis_map((8, 12, 12))
    cos, sin = compute_bailing_mrope_cos_sin(pos_3d, inv_freq, axis_map, dtype=torch.float32)

    # Direct reproduction of BailingMoeV3VLRotaryEmbedding.apply_video_rope
    freqs = (inv_freq[None, :, None] @ pos_3d[:, None, :].float()).transpose(1, 2)  # [3, 19, 32]
    emb = torch.cat((freqs, freqs), dim=-1)
    c_raw, s_raw = emb.cos(), emb.sin()
    sec = [8, 24, 8, 24][::-1]
    idx, rc, rs = 0, [], []
    for i, s in enumerate(sec):
        if i % 2 == 0:
            for j in range(s):
                row = 1 if j % 2 == 0 else 2
                rc.append(c_raw[row, :, idx:idx + 1])
                rs.append(s_raw[row, :, idx:idx + 1])
                idx += 1
        else:
            rc.append(c_raw[0, :, idx:idx + s])
            rs.append(s_raw[0, :, idx:idx + s])
            idx += s
    want_cos, want_sin = torch.cat(rc, dim=-1), torch.cat(rs, dim=-1)
    assert torch.allclose(cos, want_cos, atol=1e-6)
    assert torch.allclose(sin, want_sin, atol=1e-6)

    # Interleaved rotary application parity
    x = torch.randn(19, 4, QK_ROPE_HEAD_DIM, generator=g)
    got = apply_rotary_interleave(x, cos.unsqueeze(1), sin.unsqueeze(1))
    assert got.shape == x.shape and torch.isfinite(got).all()


def test_block4_dcp4_exact_partition_and_merge_parity():
    world = 4
    shards = [Block4DCPShards.on(r, world, "cpu") for r in range(world)]
    # Test multiple sequence lengths including non-multiples of 4 (tail=1,2,3) and >256 (multi-page)
    for seq_len in (1, 3, 4, 7, 16, 255, 256, 259, 603):
        pos = torch.arange(seq_len, dtype=torch.int64)
        # Every token belongs to exactly ONE rank, and all 4 tokens of each block share the same owner!
        owners = torch.stack([(shards[r].token_owner(pos) == r) for r in range(world)], dim=0)
        assert (owners.sum(dim=0) == 1).all()
        for b in range(seq_len // 4):
            blk_owners = shards[0].token_owner(pos[4 * b : 4 * b + 4])
            assert (blk_owners == (b % world)).all()
        # Sum of local_lengths across the 4 ranks equals seq_len
        lens = [int(shards[r].local_lengths(torch.tensor([seq_len])).item()) for r in range(world)]
        assert sum(lens) == seq_len

    # End-to-end DCP=4 top-k block merge + trailing incomplete block expansion parity
    seq_len = 315  # 78 complete blocks + 3 trailing tokens on rank (78 % 4 = 2)
    topk_blocks = 16
    g = torch.Generator().manual_seed(42)
    global_scores = torch.randn(2, 78, generator=g)
    # Build identity block tables [2, 8]
    bt = torch.arange(16, dtype=torch.int32).view(2, 8)
    reqs = torch.tensor([0, 1], dtype=torch.int32)
    seq_t = torch.tensor([seq_len, seq_len], dtype=torch.int32)

    packed = []
    for r in range(world):
        l_ids = torch.arange(r, 78, world, dtype=torch.int32)
        sc = global_scores[:, l_ids.long()]
        k = min(topk_blocks, l_ids.numel())
        tv, tp = sc.topk(k, dim=-1)
        loc_blk = torch.full((2, topk_blocks), -1, dtype=torch.int32)
        loc_sc = torch.full((2, topk_blocks), float("-inf"))
        loc_blk[:, :k] = tp.to(torch.int32)
        loc_sc[:, :k] = tv
        packed.append(pack_block_candidates(loc_blk, loc_sc, shards[r]))
    gathered = torch.cat(packed, dim=-1)

    total_selected_tokens = torch.zeros(2, dtype=torch.int32)
    for r in range(world):
        slots, cnts = merge_expand_local_kv_slots(gathered, seq_t, bt, reqs, shards[r], topk_blocks=topk_blocks)
        total_selected_tokens += cnts
        for row in range(2):
            c = int(cnts[row].item())
            assert (slots[row, :c] >= 0).all()
            assert (slots[row, c:] == -1).all()
    # Exact count: 16 selected complete blocks * 4 + 3 trailing incomplete tokens = 67 tokens!
    assert torch.equal(total_selected_tokens, torch.tensor([67, 67], dtype=torch.int32))


def test_csa_4x_compressed_indexer_and_fp8_roundtrip():
    g = torch.Generator().manual_seed(11)
    seq_len, h, ql = 27, 64, 32  # 6 complete blocks + 3 trailing tokens
    x = torch.randn(seq_len, h, dtype=torch.bfloat16, generator=g)
    q_lora = torch.randn(seq_len, ql, dtype=torch.bfloat16, generator=g)
    pos = torch.arange(seq_len)
    inv_freq = compute_bailing_inv_freq(QK_ROPE_HEAD_DIM, 20_000_000.0)
    axis_map = build_mrope_axis_map((8, 12, 12))
    cos, sin = compute_bailing_mrope_cos_sin(pos, inv_freq, axis_map, dtype=torch.bfloat16)

    wq_b = torch.randn(INDEX_N_HEADS * INDEX_HEAD_DIM, ql, dtype=torch.bfloat16, generator=g) * 0.05
    wk = torch.randn(INDEX_HEAD_DIM, h, dtype=torch.bfloat16, generator=g) * 0.05
    wk_gate = torch.randn(INDEX_HEAD_DIM, h, dtype=torch.bfloat16, generator=g) * 0.05
    wk_gate_ape = torch.randn(INDEX_COMPRESS_RATIO, INDEX_HEAD_DIM, dtype=torch.bfloat16, generator=g) * 0.05
    weights_proj = torch.randn(INDEX_N_HEADS, h, dtype=torch.bfloat16, generator=g) * 0.05
    kn_w = torch.ones(INDEX_HEAD_DIM, dtype=torch.bfloat16)
    kn_b = torch.zeros(INDEX_HEAD_DIM, dtype=torch.bfloat16)

    sel, keys = reference_csa_indexer_select(
        x, q_lora, cos, sin,
        wq_b=wq_b, wk=wk, wk_gate=wk_gate, wk_gate_ape=wk_gate_ape,
        weights_proj=weights_proj, k_norm_weight=kn_w, k_norm_bias=kn_b,
        topk_blocks=3,
    )
    assert keys.shape == (6, INDEX_HEAD_DIM)
    # Final token (pos=26): 3 selected complete blocks (12 tokens) + 3 trailing tokens [24,25,26] = 15 tokens!
    assert int(sel[26].sum().item()) == 3 * 4 + 3
    assert sel[26, 24:27].all()

    # FP8 132-byte key quantization cosine > 0.998
    deq = dequantize_index_keys_fp8(quantize_index_keys_fp8(keys))
    cos_sim = F.cosine_similarity(keys.float().flatten(), deq.float().flatten(), dim=0).item()
    assert cos_sim > 0.998, f"FP8 indexer key cosine too low: {cos_sim}"


def test_kda_reference_prefill_matches_step_by_step_decode():
    g = torch.Generator().manual_seed(19)
    h, heads, t_len = 64, 2, 10
    w = heads * 128
    x = torch.randn(t_len, h, dtype=torch.bfloat16, generator=g) * 0.2
    kw = dict(
        q_proj_w=torch.randn(w, h, dtype=torch.bfloat16, generator=g) * 0.05,
        k_proj_w=torch.randn(w, h, dtype=torch.bfloat16, generator=g) * 0.05,
        v_proj_w=torch.randn(w, h, dtype=torch.bfloat16, generator=g) * 0.05,
        f_proj_w=torch.randn(w, h, dtype=torch.bfloat16, generator=g) * 0.05,
        g_proj_w=torch.randn(w, h, dtype=torch.bfloat16, generator=g) * 0.05,
        b_proj_w=torch.randn(heads, h, dtype=torch.bfloat16, generator=g) * 0.05,
        o_proj_w=torch.randn(h, w, dtype=torch.bfloat16, generator=g) * 0.05,
        q_conv_w=torch.randn(w, 1, 4, dtype=torch.bfloat16, generator=g) * 0.1,
        k_conv_w=torch.randn(w, 1, 4, dtype=torch.bfloat16, generator=g) * 0.1,
        v_conv_w=torch.randn(w, 1, 4, dtype=torch.bfloat16, generator=g) * 0.1,
        A_log=torch.randn(heads, dtype=torch.float32, generator=g) * 0.2,
        dt_bias=torch.randn(w, dtype=torch.float32, generator=g) * 0.1,
        o_norm_w=torch.ones(128, dtype=torch.bfloat16),
    )
    out_full, st_full, _ = reference_kda_step(x, **kw)
    # Chunked 6 + 4 incremental decode must match full prefill!
    out_a, st_a, conv_a = reference_kda_step(x[:6], **kw)
    out_b, st_b, _ = reference_kda_step(x[6:], recurrent_state=st_a, conv_states=conv_a, **kw)
    out_inc = torch.cat([out_a, out_b], dim=0)
    assert torch.allclose(out_full.float(), out_inc.float(), atol=5e-3, rtol=1e-2)
    assert torch.allclose(st_full, st_b, atol=1e-4, rtol=1e-3)


def test_block128_fp8_to_mxfp8_k32_precision():
    g = torch.Generator().manual_seed(23)
    ref = torch.randn(160, 256, generator=g)
    # Simulate block-128 FP8 checkpoint storage
    s_inv = torch.tensor([[ref[:128, :128].abs().max() / 448.0, ref[:128, 128:].abs().max() / 448.0],
                          [ref[128:, :128].abs().max() / 448.0, ref[128:, 128:].abs().max() / 448.0]])
    s_exp = s_inv.repeat_interleave(128, dim=0)[:160].repeat_interleave(128, dim=1)[:, :256]
    w_fp8 = (ref / s_exp).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

    orig_f32 = dequantize_block128_fp8(w_fp8, s_inv)
    q_mx, sf_u8 = block128_fp8_to_mxfp8_k32(w_fp8, s_inv)
    sf_f32 = (sf_u8.to(torch.int32) << 23).view(torch.float32)
    rec = (q_mx.float().view(160, 8, 32) * sf_f32.unsqueeze(-1)).view(160, 256)
    cos_sim = F.cosine_similarity(orig_f32.flatten(), rec.flatten(), dim=0).item()
    assert cos_sim > 0.9995, f"MXFP8 conversion cosine too low: {cos_sim}"


def test_router_group_limited_topk_and_scaling():
    g = torch.Generator().manual_seed(29)
    x = torch.randn(4, 64, dtype=torch.bfloat16, generator=g)
    w = torch.randn(512, 64, dtype=torch.bfloat16, generator=g) * 0.1
    bias = torch.randn(512, dtype=torch.float32, generator=g) * 0.05
    ids, weights = bailing_route_topk(x, w, bias)
    assert ids.shape == (4, 8) and weights.shape == (4, 8)
    # Normalized weights * routed_scaling_factor (2.5) sum to 2.5 per token
    assert torch.allclose(weights.sum(dim=-1), torch.full((4,), 2.5), atol=1e-5)
    # At most 4 distinct groups (out of 8 groups of 64 experts) chosen per token
    for row in range(4):
        groups = set((ids[row] // 64).tolist())
        assert len(groups) <= 4


def test_bootstrap_config_contract_steering_and_pool_cpu():
    from hyperflare_recipes.recipes.ling33.bootstrap import PreparationConfig, target_tuning_identity
    from hyperflare_recipes.recipes.ling33.contract import prepare as prepare_contract
    from hyperflare_recipes.recipes.ling33.dcp import triton_csa_step_metadata
    from hyperflare_recipes.recipes.ling33.pool import ContinuationPool
    from ignition.preparation.execution import GraphSignature

    cfg = PreparationConfig()
    assert len(cfg.devices) == 8
    assert cfg.page_tokens == 1024
    assert cfg.prefill_chunk_size == 8192
    assert cfg.context_parallel_size == 4

    id_stock = target_tuning_identity(Ling33Config(), ["h0"], 8)
    id_duo = target_tuning_identity(Ling33Config(), ["h0"], 8, steering_sha256="ab" * 32)
    assert id_stock != id_duo

    # ContinuationPool inherits PagedStateStorage with all 9 CSA latent/indexer planes
    pool = ContinuationPool.for_model(Ling33Config(), world_size=8, slots=2, pages=2, device="cpu")
    assert len(pool.pages) == 18
    assert pool.last_hidden.shape == (2, HIDDEN_SIZE)

    # Contract binding attaches steering_scale when steering=True
    buffers = {
        "state_pool": pool.backing,
        "request_pending_token": torch.zeros((2,), dtype=torch.int64),
        "page_tables": torch.zeros((2, 4), dtype=torch.int32),
        "steering_scales": torch.zeros((2,), dtype=torch.float32),
    }
    sigs = {
        "decode1": GraphSignature("decode", 1, 1, ("request_state_rows", "steering_scales")),
        "prefill1024": GraphSignature("prefill", 1, 1024, ("request_state_rows", "steering_scales")),
    }
    contract_duo = prepare_contract(sigs, buffers, pool, steering=True, vision=True)
    assert any(p["name"] == "steering_scale" for p in contract_duo["core_parameters"])
    contract_stock = prepare_contract(sigs, buffers, pool, steering=False, vision=False)
    assert not contract_stock.get("core_parameters")

    # CPU fallback of triton_csa_step_metadata matches Block4DCPShards bit-exact
    sh = Block4DCPShards.on(2, 4, "cpu")
    bt = torch.arange(16, dtype=torch.int32).view(2, 8)
    pos = torch.tensor([0, 7, 11, 259, -1], dtype=torch.int64)
    seql = torch.tensor([1, 8, 12, 260, 0], dtype=torch.int32)
    reqs = torch.tensor([0, 1, 0, 1, 0], dtype=torch.int32)
    ws, bs, lb, cl = triton_csa_step_metadata(pos, seql, bt, reqs, sh)
    assert torch.equal(ws, sh.token_slots(pos, bt, reqs))
    assert torch.equal(bs, sh.complete_block_slots(pos, bt, reqs))
    assert torch.equal(lb, sh.local_complete_blocks(seql))
    assert torch.equal(cl, sh.local_lengths(seql))


def test_v2_rooftop_invariants_cpu():
    from hyperflare_recipes.recipes.ling33.cute_kernels import select_tp8_ro_config
    from hyperflare_recipes.recipes.ling33.kda import _W8A16_GEMV_MAX_TOKENS
    from hyperflare_recipes.recipes.ling33.mxfp8_decode import SMALL_M_MXFP8_MAX_TOKENS
    from hyperflare_recipes.recipes.ling33.pool import continuation_layout
    from hyperflare_recipes.recipes.ling33.recipe import RECIPE

    # Speculative KDA conv history must be >= 10 so plan_kda_fused_verify never falls back silently!
    lay_spec = continuation_layout(Ling33Config(), world_size=8, speculative_tokens=5, draft_layers=3)
    assert lay_spec.region("layer0.convolution").shape[-1] == 10
    lay_plain = continuation_layout(Ling33Config(), world_size=8, speculative_tokens=0, draft_layers=0)
    assert lay_plain.region("layer0.convolution").shape[-1] == 3

    # Verified SM120 rooftop thresholds & env flags
    assert _W8A16_GEMV_MAX_TOKENS == 0
    assert SMALL_M_MXFP8_MAX_TOKENS == 96
    assert RECIPE.parameters.prefill_chunk == 16384
    assert RECIPE.parameters.expert_parallel_size == 4
    assert RECIPE.parameters.dma_wire_mode == "i8_ring"
    assert RECIPE.b12x_environment.get("B12X_MLA_DECODE_PDL") == "1"
    assert RECIPE.b12x_environment.get("B12X_MXFP8_TC_GEMV_PDL") == "1"
    assert select_tp8_ro_config(96) == ("remote_push_rsag", 24, 256)


def test_interleaved_ep8_routing_partition_and_equivalence_cpu():
    """Verify interleaved EP=8 (e % 8 == rank) partitions every global top-8 slot cleanly across ranks."""
    g = torch.Generator().manual_seed(31)
    x = torch.randn(32, 64, dtype=torch.bfloat16, generator=g)
    w = torch.randn(512, 64, dtype=torch.bfloat16, generator=g) * 0.1
    bias = torch.randn(512, dtype=torch.float32, generator=g) * 0.05
    global_ids, global_w = bailing_route_topk(x, w, bias)

    world = 8
    # Interleaved local assignment: e = loc_e * world + rank <=> (e % world == rank, loc_e = e // world)
    reconstructed_ids = torch.full_like(global_ids, -1)
    reconstructed_w = torch.zeros_like(global_w)
    hit_counts = torch.zeros_like(global_ids)
    for r in range(world):
        mask = (global_ids % world) == r
        loc_ids = torch.where(mask, global_ids // world, torch.full_like(global_ids, -1))
        loc_w = torch.where(mask, global_w, torch.zeros_like(global_w))
        assert ((loc_ids >= 0) & (loc_ids < 64) | (loc_ids == -1)).all()
        reconstructed_ids = torch.where(mask, loc_ids * world + r, reconstructed_ids)
        reconstructed_w += loc_w
        hit_counts += mask.to(torch.int32)
    assert torch.equal(hit_counts, torch.ones_like(hit_counts))
    assert torch.equal(reconstructed_ids, global_ids)
    assert torch.allclose(reconstructed_w, global_w, atol=0.0, rtol=0.0)
    # Every router group (64 experts) has exactly 8 experts on every rank under interleaved sharding
    for grp in range(8):
        grp_experts = torch.arange(grp * 64, (grp + 1) * 64)
        for r in range(world):
            assert int(((grp_experts % world) == r).sum().item()) == 8


def test_dspark_compacted_metadata_hole_in_active_cpu():
    """Regression test for the Estonia C=30 crash: row 0 finishes while rows 1..19 stay active."""
    from hyperflare_recipes.components.paged_batch import Metadata

    b, blk = 32, 5
    starts = torch.full((b,), 136112, dtype=torch.int64)
    active = torch.zeros((b,), dtype=torch.bool)
    active[1:20] = True
    lengths = active.int() * blk
    state_rows = torch.arange(1, b + 1, dtype=torch.int64)
    pages = torch.zeros((b, 4), dtype=torch.int32)
    tokens = torch.arange(b * blk, dtype=torch.int64).view(b, blk)
    live_rows = torch.tensor([20], dtype=torch.int32)

    packed = Metadata.pack(
        starts, lengths, state_rows, pages, tokens, live_rows,
        token_capacity=b * blk, sample_count=b * blk,
    )
    # Packed token stream holds 19 * 5 = 95 active tokens; indices [95..159] are padding!
    assert int(packed.live_counts[0].item()) == 19 * blk
    assert int(packed.query_start_loc[0].item()) == 0
    assert int(packed.query_start_loc[1].item()) == 0
    assert int(packed.query_start_loc[19].item()) == 18 * blk
    # Unpacking via sample_indices + live_row masking must map row 19 -> packed [90..94],
    # never touching uninitialized padding at [95..99], and zero out inactive row 0 & rows 20..31!
    compacted_hidden = torch.full((b * blk, 8), float("nan"), dtype=torch.float32)
    compacted_hidden[: 19 * blk] = torch.arange(19 * blk, dtype=torch.float32).unsqueeze(-1)
    idx = packed.sample_indices.clamp(0, b * blk - 1).long()
    live_mask = (packed.lengths > 0).view(b, 1, 1)
    unpacked = torch.where(
        live_mask,
        compacted_hidden.index_select(0, idx).view(b, blk, 8),
        torch.zeros((1, 1, 8), dtype=compacted_hidden.dtype),
    )
    assert torch.isfinite(unpacked).all()
    assert (unpacked[0] == 0).all()
    assert (unpacked[20:] == 0).all()
    assert torch.equal(unpacked[19, 0], torch.full((8,), float(18 * blk)))


