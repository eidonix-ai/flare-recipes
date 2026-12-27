# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Ling-3.3-flash standalone HF BVT v3.3 PAIR8K MoE support."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch

from hyperflare_recipes.recipes.ling33.moe import (
    BvtPair8kExpertsWeights,
    MoELayerWeights,
    PreparedLingDenseMLP,
    PreparedLingMoE,
    _BVT33_RUNTIME_REGISTRY,
    _mask_ep_routes,
    _register_bvt33_runtime,
    DenseMLPWeights,
)
from hyperflare_recipes.recipes.ling33.recipe import (
    Ling33Parameters,
    _NATIVE_ROUTED_EXPERT_BYTES,
)


def _write_fake_bvt_ling33(
    tmp_path: Path, *, tp_degree: int = 4, shard_bytes: int = 4096
) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "bvt"}}),
        encoding="utf-8",
    )
    km = {
        k: k
        for k in (
            "w1_codes",
            "w1_expert_offsets",
            "w1_expert_rates",
            "w1_row_scales",
            "w2_codes",
            "w2_expert_offsets",
            "w2_expert_rates",
            "w2_row_scales",
        )
    }
    shards = []
    for layer in range(4, 72):
        for rank in range(tp_degree):
            fname = f"bvt_layer_{layer:02d}_r{rank}.safetensors"
            (tmp_path / fname).write_bytes(b"\x00" * shard_bytes)
            shards.append(
                {"layer": layer, "rank": rank, "file": fname, "key_mapping": km}
            )
    (tmp_path / "bvt_manifest.json").write_text(
        json.dumps(
            {
                "format": "bvt_v33_pair8k",
                "codebook": "e4m3_pair8k",
                "codec_contract": "bvt_pair_e4m3_v1",
                "tp_degree": tp_degree,
                "layers": list(range(4, 72)),
                "shards": shards,
            }
        ),
        encoding="utf-8",
    )
    return tmp_path


def test_ling33_parameters_adjust_weights_bytes_replaces_routed_with_bvt(
    tmp_path: Path,
):
    params = Ling33Parameters()
    base_bytes = 200_000_000_000

    # Non-BVT snapshot stays identical to stock accounting
    plain_dir = tmp_path / "plain"
    plain_dir.mkdir()
    (plain_dir / "config.json").write_text(json.dumps({}), encoding="utf-8")
    ctx_plain = SimpleNamespace(world_size=4, snapshot=plain_dir)
    adj_plain = params.adjust_weights_bytes(base_bytes, ctx_plain)

    # BVT snapshot replaces native routed expert bytes with exact rank-0 shard bytes
    bvt_dir = _write_fake_bvt_ling33(tmp_path / "bvt", tp_degree=4, shard_bytes=8192)
    ctx_bvt = SimpleNamespace(world_size=4, snapshot=bvt_dir)
    adj_bvt = params.adjust_weights_bytes(base_bytes, ctx_bvt)
    expected = adj_plain - (_NATIVE_ROUTED_EXPERT_BYTES // 4) + (68 * 8192)
    assert adj_bvt == expected


def test_mask_ep_routes_tensor_offset_matches_int_offset():
    topk_idx = torch.tensor([[0, 127, 128, 255, 256, 511]], dtype=torch.int32)
    topk_w = torch.tensor([[0.1, 0.2, 0.3, 0.2, 0.1, 0.1]], dtype=torch.float32)

    idx_int, w_int = _mask_ep_routes(
        topk_idx, topk_w, expert_offset=128, num_experts=128
    )
    idx_ten, w_ten = _mask_ep_routes(
        topk_idx,
        topk_w,
        expert_offset=torch.tensor([128], dtype=torch.int32),
        num_experts=128,
    )
    assert torch.equal(idx_int, idx_ten)
    assert torch.equal(w_int, w_ten)
    assert idx_ten.tolist() == [[-1, -1, 0, 127, -1, -1]]
    assert torch.allclose(
        w_ten, torch.tensor([[0.0, 0.0, 0.3, 0.2, 0.0, 0.0]], dtype=torch.float32)
    )


def test_register_bvt33_runtime_uses_rank_invariant_layer_key():
    rt_rank0 = SimpleNamespace(layer=42)
    rt_rank3 = SimpleNamespace(layer=42)
    rid0 = _register_bvt33_runtime(rt_rank0)
    rid3 = _register_bvt33_runtime(rt_rank3)
    assert rid0 == 42
    assert rid3 == 42
    assert _BVT33_RUNTIME_REGISTRY[42] is rt_rank3


def test_prepared_ling_dense_mlp_always_materializes_valid_mask_for_rank_parity():
    hidden, half = 16, 8
    weights = DenseMLPWeights(
        gate_up_proj=torch.ones((2 * half, hidden), dtype=torch.bfloat16) * 0.01,
        down_proj=torch.ones((hidden, half), dtype=torch.bfloat16) * 0.01,
        valid_intermediate=half,
    )
    src = torch.zeros((2, hidden), dtype=torch.bfloat16)
    sess = SimpleNamespace(prepare=lambda *a, **kw: None)
    mlp_full = PreparedLingDenseMLP(weights, src, session=sess, name="mlp_full")
    assert mlp_full._valid_mask is not None
    assert mlp_full._valid_mask.shape == (half,)
    assert bool(mlp_full._valid_mask.all())

    mlp_partial = PreparedLingDenseMLP(
        weights, src, session=sess, name="mlp_partial", valid_intermediate=half - 2
    )
    assert mlp_partial._valid_mask is not None
    assert mlp_partial._valid_mask.tolist() == [True] * (half - 2) + [False, False]


def test_ling33_bvt_moe_weight_container_accepts_offset_tensor():
    off = torch.tensor([128], dtype=torch.int32)
    exp = BvtPair8kExpertsWeights(
        prepared=object(),
        runtime=SimpleNamespace(layer=7),
        num_experts=128,
        hidden_size=4096,
        intermediate_size=1280,
        expert_offset=128,
        expert_offset_tensor=off,
        total_experts=512,
    )
    assert exp.expert_offset == 128
    assert exp.expert_offset_tensor is off
