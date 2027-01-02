# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA verification for GLM-5.4 prefill communication and MLA optimizations.

Covers:
1. High-priority auxiliary stream creation and fused DMA Add+RMSNorm dispatch
   and fallback in ``ConcurrentAllReduce``.
2. Transient Cycle-0 current-chunk latent cache across cold, aligned, and
   unaligned chunk boundaries under CUDA graph capture.
3. Native SM120 MXFP8 ``BatchedQuantizedProjection`` parity for ``kv_b_proj``
   across single-bank and dual-bank attention, and weight loader format
   preservation (keeping native MXFP8 without quantizing BF16 weights).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from b12x.gemm.blockscaled import MXFP8LinearWeight, pack_weight
from b12x.preparation import PreparationSession
from ignition.preparation.scratch import ScratchArena

from hyperflare_recipes.components.collectives import (
    ConcurrentAllReduce,
    _high_priority_auxiliary_stream,
)
from hyperflare_recipes.recipes.glm54.contract import (
    INDEX_RECORD_BYTES,
    LATENT_RECORD_BYTES,
    LOOP_SWA_WINDOW,
    PAGE_RECORDS,
)
from hyperflare_recipes.recipes.glm54.dcp import (
    DCP_PAGE_TOKENS,
    gather_current_latents_op,
    scatter_current_latents_op,
    warmup_dcp_kernels,
)
from hyperflare_recipes.recipes.glm54.decoder import fused_add_rms_norm
from hyperflare_recipes.recipes.glm54.indexer import IndexMetadata
from hyperflare_recipes.recipes.glm54.mla import (
    HIDDEN_SIZE,
    KV_LORA_RANK,
    QK_HEAD_DIM,
    QK_NOPE_HEAD_DIM,
    QKV_A_WIDTH,
    V_HEAD_DIM,
    MLAScratch,
    PreparedGlm54MLA,
)
from hyperflare_recipes.recipes.glm54.model import (
    Glm54Attention,
    Glm54Config,
    Glm54TextConfig,
)
from hyperflare_recipes.recipes.glm54.state import IndexState, LoopMLAState, MLAState
from hyperflare_recipes.recipes.glm54.weights import Glm54WeightLoader


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_glm54_cycle0_current_latent_cache_cold_multichunk_and_cudagraph_cuda() -> None:
    """Verify exact byte-for-byte Bank-A latent equivalence for cold, aligned, and unaligned chunks."""
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    warmup_dcp_kernels(device, dcp_size=4, max_blocks=8)

    dcp_size = 4
    max_superpages = 6
    total_linear_blocks = max_superpages * dcp_size
    total_slots = total_linear_blocks * PAGE_RECORDS  # 1,536 slots
    chunk_tokens = 256

    gen = torch.Generator(device=device).manual_seed(2027)
    gt_full = torch.randint(
        0, 256, (total_slots, LATENT_RECORD_BYTES), dtype=torch.uint8, device=device, generator=gen
    )

    linear_slab = torch.zeros(
        (total_linear_blocks, PAGE_RECORDS, LATENT_RECORD_BYTES), dtype=torch.uint8, device=device
    )
    cycle0_cache = torch.zeros((chunk_tokens, LATENT_RECORD_BYTES), dtype=torch.uint8, device=device)
    positions = torch.full((chunk_tokens,), -1, dtype=torch.int64, device=device)
    dep = torch.zeros((1,), dtype=torch.bfloat16, device=device)

    gather_current_latents_op(linear_slab, positions, cycle0_cache, [dep])
    scatter_current_latents_op(cycle0_cache, positions, linear_slab, [linear_slab])
    torch.cuda.synchronize(device)

    g_gather = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_gather):
        gather_current_latents_op(linear_slab, positions, cycle0_cache, [dep])
    g_scatter = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_scatter):
        scatter_current_latents_op(cycle0_cache, positions, linear_slab, [linear_slab])

    scenarios = [
        ("cold_prefill", 0, 256, 0),
        ("aligned_multichunk", 512, 256, 2),
        ("unaligned_with_pad_tail", 100, 200, 1),
    ]
    for name, start_pos, valid_tokens, expected_prior_sp in scenarios:
        prior_end_sp = (start_pos + DCP_PAGE_TOKENS - 1) // DCP_PAGE_TOKENS
        assert prior_end_sp == expected_prior_sp, name

        pos_vec = torch.full((chunk_tokens,), -1, dtype=torch.int64, device=device)
        pos_vec[:valid_tokens] = torch.arange(
            start_pos, start_pos + valid_tokens, dtype=torch.int64, device=device
        )
        positions.copy_(pos_vec)

        linear_slab.fill_(0x5A)
        flat = linear_slab.view(-1, LATENT_RECORD_BYTES)
        if prior_end_sp > 0:
            flat[: prior_end_sp * DCP_PAGE_TOKENS].copy_(gt_full[: prior_end_sp * DCP_PAGE_TOKENS])
        flat[start_pos : start_pos + valid_tokens].copy_(gt_full[start_pos : start_pos + valid_tokens])

        cycle0_cache.fill_(0xA5)
        g_gather.replay()

        # Simulate Cycle 1 reconstructing only prior [0, prior_end_sp * 256) superpages.
        linear_slab.fill_(0x33)
        if prior_end_sp > 0:
            flat[: prior_end_sp * DCP_PAGE_TOKENS].copy_(gt_full[: prior_end_sp * DCP_PAGE_TOKENS])

        g_scatter.replay()
        torch.cuda.synchronize(device)

        end_pos = start_pos + valid_tokens
        assert torch.equal(flat[:end_pos], gt_full[:end_pos]), f"mismatch in scenario {name}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_glm54_mxfp8_kv_b_proj_single_and_dual_bank_parity_cuda() -> None:
    """Verify native SM120 MXFP8 BatchedQuantizedProjection matches BF16 kv_b_proj on Cycle 0 and Cycle 1."""
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    rows = 64
    local_heads = 16
    kv_head_width = QK_NOPE_HEAD_DIM + V_HEAD_DIM
    text_cfg = Glm54TextConfig()
    attn_mod = Glm54Attention(text_cfg, layer_idx=26)

    gen = torch.Generator(device=device).manual_seed(777)
    kv_vals_fp8 = (
        torch.randn(local_heads * kv_head_width, KV_LORA_RANK, device=device, generator=gen) * 0.25
    ).to(torch.float8_e4m3fn)
    kv_scales_u8 = torch.randint(
        123, 129, (local_heads * kv_head_width, KV_LORA_RANK // 32), dtype=torch.uint8, device=device, generator=gen
    )
    kv_b_mxfp8 = pack_weight(kv_vals_fp8, kv_scales_u8, recipe="mxfp8")
    scale_f32 = torch.ldexp(torch.ones_like(kv_scales_u8, dtype=torch.float32), kv_scales_u8.to(torch.int32) - 127)
    kv_b_bf16 = (
        kv_vals_fp8.float().view(local_heads * kv_head_width, KV_LORA_RANK // 32, 32)
        * scale_f32.unsqueeze(-1)
    ).view(local_heads, kv_head_width, KV_LORA_RANK).to(torch.bfloat16)

    shared_weights = {
        "qkv_a_proj": torch.randn(QKV_A_WIDTH, HIDDEN_SIZE, dtype=torch.bfloat16, device=device, generator=gen) * 0.02,
        "q_b_proj": torch.randn(local_heads * QK_HEAD_DIM, 2048, dtype=torch.bfloat16, device=device, generator=gen) * 0.02,
        "o_proj": torch.randn(HIDDEN_SIZE, local_heads * V_HEAD_DIM, dtype=torch.bfloat16, device=device, generator=gen) * 0.02,
        "q_a_layernorm.weight": torch.ones(2048, dtype=torch.bfloat16, device=device),
        "kv_a_layernorm.weight": torch.ones(KV_LORA_RANK, dtype=torch.bfloat16, device=device),
        "indexer.wk": torch.randn(128, HIDDEN_SIZE, dtype=torch.bfloat16, device=device, generator=gen) * 0.02,
        "indexer.wq_b": torch.randn(32 * 128, 2048, dtype=torch.bfloat16, device=device, generator=gen) * 0.02,
        "indexer.weights_proj": torch.randn(32, HIDDEN_SIZE, dtype=torch.bfloat16, device=device, generator=gen) * 0.02,
        "indexer.k_norm.weight": torch.ones(128, dtype=torch.float32, device=device),
        "indexer.k_norm.bias": torch.zeros(128, dtype=torch.float32, device=device),
    }

    def _build_pair(kv_weight):
        weights = dict(shared_weights, kv_b_proj=kv_weight)
        blocks = 4
        state = MLAState(
            cache=torch.zeros((blocks, PAGE_RECORDS, LATENT_RECORD_BYTES), dtype=torch.uint8, device=device),
            index=IndexState(
                cache=torch.zeros((blocks, PAGE_RECORDS, INDEX_RECORD_BYTES), dtype=torch.uint8, device=device)
            ),
            loop=LoopMLAState(
                cache=torch.zeros((2, LOOP_SWA_WINDOW, LATENT_RECORD_BYTES), dtype=torch.uint8, device=device),
                window_tokens=LOOP_SWA_WINDOW,
                ring_capacity=LOOP_SWA_WINDOW,
            ),
        )
        scratch = MLAScratch.allocate(rows, local_heads, blocks, "prefill", device)
        meta = IndexMetadata.allocate(rows, 1, blocks, device, swa_blocks=blocks)
        pos = torch.arange(rows, dtype=torch.int64, device=device)
        meta.positions.copy_(pos)
        meta.mrope_positions.copy_(pos.unsqueeze(0).expand(3, -1))
        meta.token_slots.copy_(pos)
        meta.swa_token_slots.copy_(pos)
        meta.requests.zero_()
        meta.state_slots.zero_()
        meta.query_start_loc.copy_(torch.tensor([0, rows], dtype=torch.int32, device=device))
        meta.block_table[0].copy_(torch.arange(blocks, dtype=torch.int32, device=device))
        meta.swa_block_table[0].copy_(torch.arange(blocks, dtype=torch.int32, device=device))
        meta.num_tokens.fill_(rows)
        meta.num_seqs.fill_(1)

        src = torch.zeros((rows, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        workspace = ScratchArena(device, overlap=False)
        with PreparationSession(device=device, autotune=False) as session:
            c0 = PreparedGlm54MLA(
                attn_mod,
                weights,
                src,
                scratch,
                state,
                meta,
                mode="prefill",
                session=session,
                name="mla_c0",
                workspace=workspace,
            )
            c1 = c0.prepare_cycle1(
                session=session,
                name="mla_c1",
                workspace=workspace,
                scratch=scratch,
                metadata=meta,
            )
            c0.functional(session=session)
            c1.functional(session=session)
        return c0, c1, meta

    c0_bf16, c1_bf16, meta_bf16 = _build_pair(kv_b_bf16)
    c0_mx, c1_mx, meta_mx = _build_pair(kv_b_mxfp8)
    assert c0_bf16._kv_b_quantized is False and c1_bf16._kv_b_quantized is False
    assert c0_mx._kv_b_quantized is True and c1_mx._kv_b_quantized is True

    x = torch.randn((rows, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    out0_bf16, topk0_bf16, len0_bf16 = c0_bf16(x, meta_bf16)
    out0_mx, topk0_mx, len0_mx = c0_mx(x, meta_mx)
    torch.cuda.synchronize(device)
    diff0 = (out0_mx.float() - out0_bf16.float()).abs().max().item()
    assert diff0 <= 1e-2, f"Cycle 0 MXFP8 kv_b_proj max_abs={diff0}"

    out1_bf16, _, _ = c1_bf16(x, meta_bf16, prev_topk_indices=topk0_bf16, prev_selected_lengths=len0_bf16)
    out1_mx, _, _ = c1_mx(x, meta_mx, prev_topk_indices=topk0_mx, prev_selected_lengths=len0_mx)
    torch.cuda.synchronize(device)
    diff1 = (out1_mx.float() - out1_bf16.float()).abs().max().item()
    assert diff1 <= 1e-2, f"Cycle 1 dual-bank MXFP8 kv_b_proj max_abs={diff1}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_glm54_load_attention_preserves_native_mxfp8_and_bf16_kv_b_proj_cuda() -> None:
    """Verify load_attention keeps native MXFP8 kv_b_proj packed and leaves BF16 weights unquantized."""
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    cfg = Glm54Config(text_config=Glm54TextConfig())
    local_heads = 16
    kv_head_width = QK_NOPE_HEAD_DIM + V_HEAD_DIM

    def _make_stub_loader(kv_fmt: str):
        loader = object.__new__(Glm54WeightLoader)
        loader.config = cfg
        loader.device = device
        loader.online_mxfp8 = False
        loader.shard = SimpleNamespace(partition=lambda n: (0, local_heads))
        loader._layer = lambda idx: f"model.layers.{idx}"
        loader._load_projection_group = lambda *a, **k: "qkv_a"
        loader._load_projection = lambda *a, **k: "proj"
        loader.load_tensor = lambda name, **k: name
        loader._scale_name_for = lambda _p: "weight_scale_inv"
        loader.linear_format = lambda p: kv_fmt if p.endswith(".kv_b_proj") else "bfloat16"
        loader.load_linear_group = lambda prefixes, *, row_ranges, scale_name: pack_weight(
            torch.zeros((local_heads * kv_head_width, KV_LORA_RANK), dtype=torch.float8_e4m3fn, device=device),
            torch.full((local_heads * kv_head_width, KV_LORA_RANK // 32), 127, dtype=torch.uint8, device=device),
            recipe="mxfp8",
        )
        loader._load_bf16_or_dequant_mxfp8 = lambda _p, *, extent: torch.zeros(
            (local_heads * kv_head_width, KV_LORA_RANK), dtype=torch.bfloat16, device=device
        )
        return loader

    mx_attn = _make_stub_loader("mxfp8").load_attention(3)
    assert isinstance(mx_attn["kv_b_proj"], MXFP8LinearWeight)

    bf16_attn = _make_stub_loader("bfloat16").load_attention(3)
    assert isinstance(bf16_attn["kv_b_proj"], torch.Tensor)
    assert bf16_attn["kv_b_proj"].dtype == torch.bfloat16
    assert tuple(bf16_attn["kv_b_proj"].shape) == (local_heads, kv_head_width, KV_LORA_RANK)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_concurrent_all_reduce_high_priority_stream_and_fused_add_rms_fallback_cuda() -> None:
    """Verify high-priority aux stream creation and ConcurrentAllReduce fused/fallback Add+RMSNorm."""
    import cuda.bindings.driver as cuda

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    ws = ScratchArena(device, overlap=True)
    hp_stream = _high_priority_auxiliary_stream(ws)
    assert hp_stream is _high_priority_auxiliary_stream(ws)
    pstatus, _least, greatest = cuda.cuCtxGetStreamPriorityRange()
    if pstatus == cuda.CUresult.CUDA_SUCCESS and greatest < 0:
        st, prio = cuda.cuStreamGetPriority(cuda.CUstream(hp_stream.cuda_stream))
        assert st == cuda.CUresult.CUDA_SUCCESS and prio == greatest

    rows, hidden = 16, 128
    src = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device)
    res = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device)
    w = torch.randn((hidden,), dtype=torch.bfloat16, device=device)
    ref_res, ref_norm = fused_add_rms_norm(res, src, w, 1e-5)

    cr = object.__new__(ConcurrentAllReduce)
    cr.supports_fused_add_rms_norm = False
    cr.stream = hp_stream
    cr.stream_handle = hp_stream.cuda_stream
    cr.start = lambda s, **_kw: SimpleNamespace(source=s, output=s.clone(), dependencies=[])
    cr.finish = lambda p, _dep: p.output
    pending = cr.start_add_rms_norm(src, res, w, 1e-5)
    assert pending.fused is False
    got_res, got_norm = cr.finish_add_rms_norm(pending, src, fallback_fn=fused_add_rms_norm)
    assert torch.equal(got_res, ref_res)
    assert torch.equal(got_norm, ref_norm)


def test_join_all_reduce_add_rms_norm_preserves_residual_and_weight_lifetimes() -> None:
    """Verify fused PendingAllReduceAddRmsNorm and join op keep residual and weight live."""
    from hyperflare_recipes.components.collectives import PendingAllReduceAddRmsNorm

    arg_names = [
        arg.name for arg in torch.ops.flare.join_all_reduce_add_rms_norm.default._schema.arguments
    ]
    assert "residual" in arg_names
    assert "weight" in arg_names
    src = torch.zeros((4, 8), dtype=torch.bfloat16)
    res = torch.zeros_like(src)
    w = torch.ones((8,), dtype=torch.bfloat16)
    pending = PendingAllReduceAddRmsNorm(
        source=src,
        res_out=torch.empty_like(src),
        norm_out=torch.empty_like(src),
        dependencies=[],
        fused=True,
        residual=res,
        weight=w,
    )
    assert pending.residual is res
    assert pending.weight is w
