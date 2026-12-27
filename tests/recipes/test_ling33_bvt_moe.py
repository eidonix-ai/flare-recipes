# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Ling-3.3-flash standalone HF BVT v3.3 PAIR8K MoE + TP4 rooftop support."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from hyperflare_recipes.recipes.ling33 import RECIPE
from hyperflare_recipes.recipes.ling33.recipe import Ling33Parameters
from hyperflare_recipes.recipes.ling33.weights import estimate_rank_weight_bytes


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


def test_ling33_recipe_advertises_tp4_and_tp8_with_dspark():
    assert 4 in RECIPE.ranks
    assert 8 in RECIPE.ranks
    dspark = RECIPE.speculative_methods["dspark"]
    assert 4 in dspark.ranks and 8 in dspark.ranks


def test_ling33_parameters_adjust_weights_bytes_replaces_routed_with_bvt(
    tmp_path: Path,
):
    params = Ling33Parameters()
    base_bytes = 200_000_000_000

    bvt_dir = _write_fake_bvt_ling33(tmp_path / "bvt", tp_degree=4, shard_bytes=8192)
    ctx_bvt = SimpleNamespace(world_size=4, snapshot=bvt_dir)
    adj_bvt = params.adjust_weights_bytes(base_bytes, ctx_bvt)
    est = estimate_rank_weight_bytes(4, vision=False, host_embedding=params.host_embedding)
    expected = (est["total"] - est["routed_moe"]) + (68 * 8192)
    assert adj_bvt == expected
