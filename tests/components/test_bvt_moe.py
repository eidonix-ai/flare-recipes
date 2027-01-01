# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for fail-closed standalone Hugging Face BVT (PAIR8K) loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hyperflare_recipes.components.bvt_moe import (
    detect_bvt_checkpoint,
    estimate_bvt_rank_bytes,
)


def _write_fake_bvt_checkpoint(
    root: Path,
    *,
    layers: tuple[int, ...] = (3, 4),
    tp_degree: int = 2,
    omit_file_for: tuple[int, int] | None = None,
    fmt: str = "bvt_v33_pair8k",
    codebook: str = "e4m3_pair8k",
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "glm_loop",
        "quantization_config": {
            "quant_method": "bvt",
            "format": fmt,
            "codebook": codebook,
            "tp_degree": tp_degree,
            "bvt_manifest": "bvt_manifest.json",
            "pair8k_lut_sha256": "a" * 64,
        },
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    shards = []
    for li in layers:
        for rk in range(tp_degree):
            fname = f"bvt_layer_{li:02d}_r{rk}.safetensors"
            if omit_file_for != (li, rk):
                (root / fname).write_bytes(b"0" * 128)
            prefix = f"model.layers.{li}.mlp.bvt_tp{tp_degree}_r{rk}"
            shards.append(
                {
                    "layer": li,
                    "rank": rk,
                    "file": fname,
                    "key_mapping": {
                        k: f"{prefix}.{k}"
                        for k in (
                            "w1_codes",
                            "w1_expert_offsets",
                            "w1_expert_rates",
                            "w1_row_scales",
                            "w2_codes",
                            "w2_expert_offsets",
                            "w2_expert_rates",
                            "w2_row_scales",
                            "pair8k_lut_u16",
                        )
                    },
                    "meta": {
                        "num_experts": 16,
                        "hidden_in": 512,
                        "intermediate": 128,
                        "clamp_scale": 0.0,
                        "byte_ledger": {
                            "total_resident_bytes": 1024,
                            "lut_bytes": 8192,
                        },
                    },
                }
            )
    manifest = {
        "schema": "bvt_hf_standalone_v1",
        "format": fmt,
        "codebook": codebook,
        "tp_degree": tp_degree,
        "layers": list(layers),
        "ranks": list(range(tp_degree)),
        "pair8k_lut_sha256": "a" * 64,
        "shards": shards,
    }
    (root / "bvt_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_non_bvt_checkpoint_returns_none(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "mxfp8"}}),
        encoding="utf-8",
    )
    assert detect_bvt_checkpoint(tmp_path) is None


def test_missing_manifest_fails_closed(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "bvt"}}),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="bvt_manifest.json"):
        detect_bvt_checkpoint(tmp_path)


def test_missing_layer_or_shard_file_fails_closed(tmp_path: Path) -> None:
    _write_fake_bvt_checkpoint(tmp_path / "missing_layer", layers=(3,), tp_degree=2)
    with pytest.raises(FileNotFoundError, match="layer=4"):
        detect_bvt_checkpoint(
            tmp_path / "missing_layer", expected_layers=(3, 4), world_size=2
        )

    _write_fake_bvt_checkpoint(
        tmp_path / "missing_file", layers=(3, 4), tp_degree=2, omit_file_for=(4, 1)
    )
    with pytest.raises(FileNotFoundError, match="bvt_layer_04_r1.safetensors"):
        detect_bvt_checkpoint(
            tmp_path / "missing_file", expected_layers=(3, 4), world_size=2
        )


def test_tp_degree_mismatch_fails_closed(tmp_path: Path) -> None:
    _write_fake_bvt_checkpoint(tmp_path, layers=(3, 4), tp_degree=4)
    with pytest.raises(ValueError, match="tp_degree=4"):
        detect_bvt_checkpoint(tmp_path, expected_layers=(3, 4), world_size=2)


def test_unsupported_format_fails_closed(tmp_path: Path) -> None:
    _write_fake_bvt_checkpoint(
        tmp_path, fmt="bvt_v99_unknown", codebook="unknown_cb", tp_degree=2
    )
    with pytest.raises(ValueError, match="Unsupported BVT checkpoint"):
        detect_bvt_checkpoint(tmp_path, world_size=2)


def test_valid_pair8k_checkpoint_and_byte_estimate(tmp_path: Path) -> None:
    _write_fake_bvt_checkpoint(tmp_path, layers=(3, 4), tp_degree=2)
    src = detect_bvt_checkpoint(tmp_path, expected_layers=(3, 4), world_size=2)
    assert src is not None
    assert src.tp_degree == 2
    assert src.layers == (3, 4)
    assert src.lut_sha256 == "a" * 64
    assert len(src.manifest_sha256) == 64
    assert estimate_bvt_rank_bytes(src, rank=0) == 2 * (1024 + 8192)
    assert src.require_shard(3, 0).meta.get("w2_output_h512_fused", False) is False


def test_general_codebook_contract_v1(tmp_path: Path) -> None:
    root = tmp_path / "custom_cb"
    root.mkdir(parents=True, exist_ok=True)
    lut_sha = "b" * 64
    cfg = {
        "model_type": "nemotron_h",
        "quantization_config": {
            "quant_method": "bvt",
            "codec_contract": "bvt_pair_e4m3_v1",
            "format": "bvt_v33_pair8k",
            "codebook": "custom_kmeans_v2",
            "tp_degree": 1,
            "bvt_manifest": "bvt_manifest.json",
            "lut": {
                "tensor_name": "codebook_lut_u16",
                "lut_entries": 4096,
                "num_luts": 8,
                "sign_xor_mode": "none",
                "sha256": lut_sha,
            },
        },
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (root / "bvt_layer_00_r0.safetensors").write_bytes(b"0" * 64)
    manifest = {
        "schema": "bvt_hf_standalone_v1",
        "codec_contract": "bvt_pair_e4m3_v1",
        "format": "bvt_v33_pair8k",
        "codebook": "custom_kmeans_v2",
        "tp_degree": 1,
        "layers": [0],
        "ranks": [0],
        "lut": cfg["quantization_config"]["lut"],
        "shards": [
            {
                "layer": 0,
                "rank": 0,
                "file": "bvt_layer_00_r0.safetensors",
                "key_mapping": {
                    k: f"model.layers.0.mlp.bvt_tp1_r0.{k}"
                    for k in (
                        "w1_codes",
                        "w1_expert_offsets",
                        "w1_expert_rates",
                        "w1_row_scales",
                        "w2_codes",
                        "w2_expert_offsets",
                        "w2_expert_rates",
                        "w2_row_scales",
                        "codebook_lut_u16",
                    )
                },
                "meta": {
                    "num_experts": 16,
                    "hidden_in": 512,
                    "intermediate": 128,
                    "activation": "relu2",
                    "clamp_scale": 16.0,
                    "lut": cfg["quantization_config"]["lut"],
                    "byte_ledger": {"total_resident_bytes": 2048, "lut_bytes": 65536},
                },
            }
        ],
    }
    (root / "bvt_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    src = detect_bvt_checkpoint(root, expected_layers=(0,), world_size=1)
    assert src is not None
    assert src.codec_contract == "bvt_pair_e4m3_v1"
    assert src.codebook == "custom_kmeans_v2"
    assert src.lut_sha256 == lut_sha
    assert estimate_bvt_rank_bytes(src, rank=0) == 2048 + 65536


def test_unknown_codec_contract_fails_closed(tmp_path: Path) -> None:
    _write_fake_bvt_checkpoint(tmp_path, tp_degree=1)
    m_path = tmp_path / "bvt_manifest.json"
    m = json.loads(m_path.read_text(encoding="utf-8"))
    m["codec_contract"] = "bvt_unknown_v9"
    m_path.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported BVT checkpoint"):
        detect_bvt_checkpoint(tmp_path, world_size=1)


def test_top_level_manifest_defaults_propagate_to_shards(tmp_path: Path) -> None:
    root = tmp_path / "top_level_meta"
    root.mkdir(parents=True, exist_ok=True)
    lut_sha = "c" * 64
    cfg = {
        "model_type": "glm_loop",
        "quantization_config": {
            "quant_method": "bvt",
            "codec_contract": "bvt_pair_e4m3_v1",
            "tp_degree": 1,
            "bvt_manifest": "bvt_manifest.json",
        },
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    for li in (0, 1):
        (root / f"bvt_layer_{li:02d}_r0.safetensors").write_bytes(b"0" * 64)
    manifest = {
        "schema": "bvt_hf_standalone_v1",
        "codec_contract": "bvt_pair_e4m3_v1",
        "tp_degree": 1,
        "hidden_in": 6144,
        "intermediate": 512,
        "num_experts": 256,
        "activation": "relu2",
        "clamp_scale": 16.0,
        "apply_h128_in": False,
        "apply_h128_mid": True,
        "w2_output_h512_fused": False,
        "lut": {
            "tensor_name": "codebook_lut_u16",
            "dtype": "e4m3x2",
            "lut_entries": 4096,
            "num_luts": 8,
            "sign_xor_mode": "pair_msb",
            "sha256": lut_sha,
        },
        "shards": [
            {
                "layer": 0,
                "rank": 0,
                "file": "bvt_layer_00_r0.safetensors",
                "key_mapping": {
                    k: f"l0.{k}"
                    for k in (
                        "w1_codes",
                        "w1_expert_offsets",
                        "w1_expert_rates",
                        "w1_row_scales",
                        "w2_codes",
                        "w2_expert_offsets",
                        "w2_expert_rates",
                        "w2_row_scales",
                        "codebook_lut_u16",
                    )
                },
                # Omit activation / clamp_scale / lut / apply_h128_* at shard level.
                "meta": {"byte_ledger": {"total_resident_bytes": 1000}},
            },
            {
                "layer": 1,
                "rank": 0,
                "file": "bvt_layer_01_r0.safetensors",
                "key_mapping": {
                    k: f"l1.{k}"
                    for k in (
                        "w1_codes",
                        "w1_expert_offsets",
                        "w1_expert_rates",
                        "w1_row_scales",
                        "w2_codes",
                        "w2_expert_offsets",
                        "w2_expert_rates",
                        "w2_row_scales",
                        "codebook_lut_u16",
                    )
                },
                # Shard-level override takes precedence over top-level defaults.
                "meta": {
                    "clamp_scale": 0.0,
                    "lut": {"sign_xor_mode": "none"},
                    "byte_ledger": {"total_resident_bytes": 2000},
                },
            },
        ],
    }
    (root / "bvt_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    src = detect_bvt_checkpoint(root, expected_layers=(0, 1), world_size=1)
    assert src is not None
    m0 = src.resolve_shard_meta(src.require_shard(0, 0))
    m1 = src.resolve_shard_meta(src.require_shard(1, 0))
    assert m0["activation"] == "relu2"
    assert m0["clamp_scale"] == 16.0
    assert m0["apply_h128_in"] is False
    assert m0["apply_h128_mid"] is True
    assert m0["w2_output_h512_fused"] is False
    assert m0["lut"]["lut_entries"] == 4096
    assert m0["lut"]["num_luts"] == 8
    assert m0["lut"]["sign_xor_mode"] == "pair_msb"
    assert m0["lut"]["sha256"] == lut_sha
    assert m1["activation"] == "relu2"
    assert m1["clamp_scale"] == 0.0
    assert m1["lut"]["sign_xor_mode"] == "none"
    assert m1["lut"]["sha256"] == lut_sha
    # lut_bytes omitted in byte_ledger -> computed as 4096 * 2 * 8 = 65536 per layer.
    assert estimate_bvt_rank_bytes(src, rank=0) == (1000 + 65536) + (2000 + 65536)


def test_hyb_n32k64_metadata_forwarding_and_int8_contract_rejected(tmp_path: Path) -> None:
    root = tmp_path / "hyb_n32k64_ds41"
    root.mkdir(parents=True, exist_ok=True)
    lut_sha = "d" * 64
    cfg = {
        "model_type": "deepseek_v41",
        "architectures": ["DeepseekV41ForCausalLM"],
        "quantization_config": {
            "quant_method": "bvt",
            "codec_contract": "bvt_pair_e4m3_v1",
            "format": "bvt_v4_n32k64",
            "codebook": "hyb_e4m3",
            "tp_degree": 4,
            "bvt_manifest": "bvt_manifest.json",
        },
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    shards = []
    for rk in range(4):
        fname = f"bvt_layer_00_r{rk}.safetensors"
        (root / fname).write_bytes(b"0" * 64)
        shards.append(
            {
                "layer": 0,
                "rank": rk,
                "file": fname,
                "key_mapping": {
                    k: f"l0_r{rk}.{k}"
                    for k in (
                        "w1_codes",
                        "w1_expert_offsets",
                        "w1_expert_rates",
                        "w1_row_scales",
                        "w2_codes",
                        "w2_expert_offsets",
                        "w2_expert_rates",
                        "w2_row_scales",
                        "codebook_lut_u16",
                    )
                },
                "meta": {"byte_ledger": {"total_resident_bytes": 4096, "lut_bytes": 8192}},
            }
        )
    manifest = {
        "schema": "bvt_hf_standalone_v1",
        "codec_contract": "bvt_pair_e4m3_v1",
        "format": "bvt_v4_n32k64",
        "codebook": "hyb_e4m3",
        "tp_degree": 4,
        "tile_layout": "hyb_n32k64",
        "sign_xor_mode": "hash_msb_d2",
        "rate_ids": [0, 1, 3, 5, 6, 7],
        "rate_k_step": [3, 4, 5, 6, 7, 8],
        "rate_s_bits": [11, 11, 11, 10, 9, 8],
        "apply_h128_in": True,
        "apply_h128_mid": True,
        "w2_output_h512_fused": False,
        "lut": {
            "tensor_name": "codebook_lut_u16",
            "lut_entries": 4096,
            "num_luts": 1,
            "sha256": lut_sha,
        },
        "shards": shards,
    }
    (root / "bvt_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    src = detect_bvt_checkpoint(root, expected_layers=(0,), world_size=4)
    assert src is not None
    assert src.tp_degree == 4
    assert src.format == "bvt_v4_n32k64"
    assert src.codebook == "hyb_e4m3"
    m0 = src.resolve_shard_meta(src.require_shard(0, 0))
    assert m0["tile_layout"] == "hyb_n32k64"
    assert m0["sign_xor_mode"] == "hash_msb_d2"
    assert m0["rate_ids"] == [0, 1, 3, 5, 6, 7]
    assert m0["rate_k_step"] == [3, 4, 5, 6, 7, 8]
    assert m0["rate_s_bits"] == [11, 11, 11, 10, 9, 8]
    assert m0["lut"]["lut_entries"] == 4096

    # Wrong TP degree fails closed.
    with pytest.raises(ValueError, match="tp_degree=4"):
        detect_bvt_checkpoint(root, expected_layers=(0,), world_size=2)

    # Unsupported codec_contract (e.g. non-e4m3) fails closed.
    manifest["codec_contract"] = "bvt_unsupported_contract_v1"
    (root / "bvt_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported BVT checkpoint"):
        detect_bvt_checkpoint(root, world_size=4)


def test_deepseek41_bvt_config_block_size_policy_and_record_tensors(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace
    import torch

    from ignition.parameters import ParameterContext
    from hyperflare_recipes.components import moe as moe_mod
    from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.deepseek41.config import (
        ModelConfig,
        QUALIFIED_ENCODER_SCHEDULE,
        TEXT_GEOMETRY,
    )
    from hyperflare_recipes.recipes.deepseek41.recipe import (
        DeepSeek41Parameters,
        RECIPE,
        _inspect_trellismx_replacement,
    )
    from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader

    # 1. ModelConfig.from_dict accepts quant_method="bvt" + bvt_pair_e4m3_v1 and rejects invalid contracts.
    text_cfg = {**TEXT_GEOMETRY, **QUALIFIED_ENCODER_SCHEDULE}
    valid_raw = {
        "model_type": "deepseek_v41",
        "architectures": ["DeepseekV41ForCausalLM"],
        "text_config": text_cfg,
        "quantization_config": {
            "quant_method": "bvt",
            "codec_contract": "bvt_pair_e4m3_v1",
            "tp_degree": 2,
        },
    }
    mcfg = ModelConfig.from_dict(valid_raw)
    assert mcfg.quantization["quant_method"] == "bvt"

    bad_raw = {
        **valid_raw,
        "quantization_config": {"quant_method": "bvt", "codec_contract": "bvt_bad_v1"},
    }
    with pytest.raises(ValueError, match="Unsupported DeepSeek V4.1 BVT codec_contract"):
        ModelConfig.from_dict(bad_raw)

    # 2. DeepSeekWeightLoader.block_size falls back to 32 when weight_block_size is omitted on BVT checkpoints.
    loader = DeepSeekWeightLoader.__new__(DeepSeekWeightLoader)
    loader.config = mcfg
    loader._bvt_source = object()
    assert loader.block_size == 32

    # 3. Standalone BVT checkpoint inspection sets bvt_tp_degree, trellismx_sidecar_bytes, pins TP world size,
    #    and preserves #747 ZRA + host-staging reclaim + persistent_decode via trellismx=True policy.
    ckpt_dir = tmp_path / "ds41_bvt_tp2"
    _write_fake_bvt_checkpoint(ckpt_dir, layers=(0, 1), tp_degree=2, fmt="bvt_v4_n32k64", codebook="hyb_e4m3")
    inspected = _inspect_trellismx_replacement(ckpt_dir, RECIPE.checkpoints[0])
    assert inspected is not None
    assert inspected.bvt_tp_degree == 2
    assert inspected.trellismx_sidecar_bytes == 2 * 2 * (1024 + 8192)

    params = DeepSeek41Parameters(row_shard_prefill=True, row_shard_attention=True)
    fake_gpu = SimpleNamespace(index=0, capability=(12, 0), total_bytes=96 << 30, free_bytes=90 << 30, integrated=False)
    ctx_tp2 = ParameterContext(
        recipe=RECIPE,
        checkpoint=inspected,
        root=params,
        gpus=(fake_gpu, fake_gpu),
        world_size=2,
    )
    assert params.filter_world_sizes((1, 2, 3, 4, 6), ctx_tp2) == (2,)
    assert params.adjust_headroom_bytes(8 << 30, ctx_tp2) == 0
    pol_tp2 = params.resolve_policy(ctx_tp2)
    assert pol_tp2.memory.zero_rep_attention is True
    assert pol_tp2.memory.embed_host is True
    assert pol_tp2.decode.persistent_decode is True

    # PreparationConfig enforces bvt_tp_degree and passes trellismx=True into resolved policy.
    prep_cfg = PreparationConfig(
        parameters=params,
        devices=(0, 1),
        is_sm121=False,
        bvt_tp_degree=2,
    )
    assert prep_cfg.policy is not None
    assert prep_cfg.policy.memory.zero_rep_attention is True
    assert prep_cfg.policy.decode.persistent_decode is True
    with pytest.raises(ValueError):
        PreparationConfig(parameters=params, devices=(0, 1, 2, 3), is_sm121=False, bvt_tp_degree=2)
    # Online TP-splitting widens allowed world sizes via bvt_supported_world_sizes while still rejecting unaligned TP=4.
    prep_split = PreparationConfig(
        parameters=DeepSeek41Parameters(),
        devices=(0, 1, 2),
        is_sm121=False,
        bvt_tp_degree=1,
        bvt_supported_world_sizes=(1, 2, 3, 6),
    )
    assert prep_split.bvt_supported_world_sizes == (1, 2, 3, 6)
    with pytest.raises(ValueError):
        PreparationConfig(
            parameters=DeepSeek41Parameters(),
            devices=(0, 1, 2, 3),
            is_sm121=False,
            bvt_tp_degree=1,
            bvt_supported_world_sizes=(1, 2, 3, 6),
        )

    # 4. record_routed_expert_tensors records p8.runtime.persistent_tensors.
    recorded: list[torch.Tensor] = []
    monkeypatch.setattr(moe_mod, "record_numeric_tensor", lambda t: recorded.append(t))
    t_codes = torch.zeros((16,), dtype=torch.uint8)
    t_lut = torch.zeros((32,), dtype=torch.uint8)
    fake_rt = SimpleNamespace(
        persistent_tensors=("w1_codes", "pair8k_lut_u8"),
        w1_codes=t_codes,
        pair8k_lut_u8=t_lut,
    )
    fake_experts = SimpleNamespace(
        _impl=SimpleNamespace(
            representation=SimpleNamespace(
                value=SimpleNamespace(p8=SimpleNamespace(runtime=fake_rt), trellis=None)
            )
        )
    )
    moe_mod.record_routed_expert_tensors(fake_experts)
    assert recorded == [t_codes, t_lut]


def test_deepseek41_universal_tp1_bvt_online_split_policy_and_validation(tmp_path: Path) -> None:
    from dataclasses import replace
    from types import SimpleNamespace

    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext
    from hyperflare_recipes.recipes.deepseek41.recipe import (
        DeepSeek41Parameters,
        RECIPE,
        _inspect_trellismx_replacement,
    )

    root = tmp_path / "ds41_bvt_tp1_universal"
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "deepseek_v41",
        "quantization_config": {
            "quant_method": "bvt",
            "codec_contract": "bvt_pair_e4m3_v1",
            "format": "bvt_v4_n32k64",
            "codebook": "hyb_e4m3",
            "tp_degree": 1,
            "tile_layout": "hyb_n32k64",
            "sign_xor_mode": "hash_msb_d2",
            "w1_sign_xor_mode": "hash_msb_d2",
            "w2_sign_xor_mode": "pair_msb_swap",
            "bvt_manifest": "bvt_manifest.json",
            "lut": {"tensor_name": "codebook_lut_u16", "lut_entries": 4096, "num_luts": 1},
            "w2_lut": {"tensor_name": "w2_codebook_lut_u16", "lut_entries": 4096, "num_luts": 1},
        },
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (root / "bvt_layer_00_r0.safetensors").write_bytes(b"0" * 128)
    manifest = {
        "schema": "bvt_hf_standalone_v1",
        "codec_contract": "bvt_pair_e4m3_v1",
        "format": "bvt_v4_n32k64",
        "codebook": "hyb_e4m3",
        "tp_degree": 1,
        "tile_layout": "hyb_n32k64",
        "sign_xor_mode": "hash_msb_d2",
        "w1_sign_xor_mode": "hash_msb_d2",
        "w2_sign_xor_mode": "pair_msb_swap",
        "apply_h128_mid": True,
        "num_experts": 384,
        "hidden_in": 5120,
        "intermediate": 2304,
        "lut": cfg["quantization_config"]["lut"],
        "w2_lut": cfg["quantization_config"]["w2_lut"],
        "shards": [
            {
                "layer": 0,
                "rank": 0,
                "file": "bvt_layer_00_r0.safetensors",
                "key_mapping": {
                    k: f"l0.{k}"
                    for k in (
                        "w1_codes",
                        "w1_expert_offsets",
                        "w1_expert_rates",
                        "w1_row_scales",
                        "w2_codes",
                        "w2_expert_offsets",
                        "w2_expert_rates",
                        "w2_row_scales",
                        "codebook_lut_u16",
                        "w2_codebook_lut_u16",
                    )
                },
                "meta": {
                    "byte_ledger": {
                        "total_resident_bytes": 12_000_000,
                        "w2_row_scales_bytes": 3_000_000,
                        "metadata_bytes": 6_000,
                        "lut_bytes": 8192,
                        "w2_lut_bytes": 8192,
                    }
                },
            }
        ],
    }
    (root / "bvt_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    inspected = _inspect_trellismx_replacement(root, RECIPE.checkpoints[0])
    assert inspected is not None
    assert inspected.bvt_tp_degree == 1
    # DeepSeek V4.1 I=2304 with apply_h128_mid=True supports TP=1,2,3,6 and rejects TP=4.
    assert inspected.bvt_supported_world_sizes == (1, 2, 3, 6)
    rank_bytes = dict(inspected.bvt_rank_bytes_by_world)
    assert set(rank_bytes.keys()) == {1, 2, 3, 6}
    assert rank_bytes[1] > rank_bytes[2] > rank_bytes[3] > rank_bytes[6]

    params = DeepSeek41Parameters()
    fake_gpu = SimpleNamespace(
        index=0, capability=(12, 0), total_bytes=96 << 30, free_bytes=90 << 30, integrated=False
    )
    ctx_tp2 = ParameterContext(
        recipe=RECIPE, checkpoint=inspected, root=params, gpus=(fake_gpu, fake_gpu), world_size=2
    )
    assert params.filter_world_sizes((1, 2, 3, 4, 6), ctx_tp2) == (1, 2, 3, 6)
    params.validate(ctx_tp2)
    # Splitting TP=1 -> TP=2 adds back un-divided replicated bytes (w2_row_scales + metadata + W1/W2 LUTs).
    base_tp2 = RECIPE.base_weights_bytes(inspected, 2, params.speculation)
    adj_tp2 = params.adjust_weights_bytes(base_tp2, ctx_tp2)
    replicated_extra_tp2 = rank_bytes[2] - (inspected.trellismx_sidecar_bytes // 2)
    assert replicated_extra_tp2 > 0
    ctx_tp2_no_table = ParameterContext(
        recipe=RECIPE,
        checkpoint=replace(inspected, bvt_rank_bytes_by_world=None),
        root=params,
        gpus=(fake_gpu, fake_gpu),
        world_size=2,
    )
    adj_tp2_no_table = params.adjust_weights_bytes(base_tp2, ctx_tp2_no_table)
    assert adj_tp2 - adj_tp2_no_table == replicated_extra_tp2

    ctx_tp4 = ParameterContext(
        recipe=RECIPE, checkpoint=inspected, root=params, gpus=(fake_gpu,) * 4, world_size=4
    )
    with pytest.raises(UsageError, match="compatible tensor-parallel sizes"):
        params.validate(ctx_tp4)
