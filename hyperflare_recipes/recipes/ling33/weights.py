# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ling-3.3-flash checkpoint weight loading, block-128 FP8 -> MXFP8 conversion, and WARMIND DUO sidecar."""

from __future__ import annotations

import gc
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.steering import SteeringSidecarV2
from ignition.preparation.rebuild_manifest import weight_container

from .config import (
    DENSE_INTERMEDIATE_SIZE,
    HIDDEN_SIZE,
    KDA_HEAD_DIM,
    MOE_INTERMEDIATE_SIZE,
    NUM_ATTENTION_HEADS,
    NUM_EXPERTS,
    NUM_LAYERS,
    SHARED_EXPERT_INTERMEDIATE_SIZE,
    VOCAB_SIZE,
    Ling33Config,
)
from .vision import Ling33VisionWeights

if TYPE_CHECKING:
    from b12x.moe.fused_moe import PreparedExperts


def dequantize_block128_fp8(
    weight_fp8: torch.Tensor,
    scale_inv: torch.Tensor,
    *,
    block_size: int = 128,
) -> torch.Tensor:
    """Dequantize a 2D block-128 FP8 E4M3 tensor ``[N, K]`` with FP32 ``scale_inv`` to FP32."""
    n, k = weight_fp8.shape
    bn = (n + block_size - 1) // block_size
    bk = (k + block_size - 1) // block_size
    if tuple(scale_inv.shape) != (bn, bk):
        raise ValueError(
            f"scale_inv shape {tuple(scale_inv.shape)} does not match ({bn}, {bk}) for weight {tuple(weight_fp8.shape)}"
        )
    scale_exp = (
        scale_inv.float()
        .repeat_interleave(block_size, dim=0)[:n]
        .repeat_interleave(block_size, dim=1)[:, :k]
    )
    return weight_fp8.to(torch.float32) * scale_exp


def dequantize_block128_fp8_slice(
    weight_fp8_slice: torch.Tensor,
    full_scale_inv: torch.Tensor,
    *,
    row_start: int = 0,
    row_end: int | None = None,
    col_start: int = 0,
    col_end: int | None = None,
    block_size: int = 128,
) -> torch.Tensor:
    """Exact dequantization of an arbitrary 2D slice ``[row_start:row_end, col_start:col_end]``
    even when ``row_start`` or ``col_start`` straddles a 128-block scale boundary (e.g. TP=8 ``I_local=160``).
    """
    n_s, k_s = weight_fp8_slice.shape
    r0 = int(row_start)
    r1 = r0 + n_s if row_end is None else int(row_end)
    c0 = int(col_start)
    c1 = c0 + k_s if col_end is None else int(col_end)
    assert r1 - r0 == n_s and c1 - c0 == k_s

    br0, br1 = r0 // block_size, (r1 - 1) // block_size + 1
    bc0, bc1 = c0 // block_size, (c1 - 1) // block_size + 1
    sub_scale = full_scale_inv[br0:br1, bc0:bc1].float()
    r_off = r0 - br0 * block_size
    c_off = c0 - bc0 * block_size
    scale_exp = (
        sub_scale.repeat_interleave(block_size, dim=0)[r_off : r_off + n_s]
        .repeat_interleave(block_size, dim=1)[:, c_off : c_off + k_s]
    )
    return weight_fp8_slice.to(torch.float32) * scale_exp


def quantize_fp32_to_mxfp8_k32(x_fp32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[..., K]`` (``K % 32 == 0``) FP32 tensor to ``(float8_e4m3fn, uint8 UE8M0 [..., K//32])``.

    Uses exact power-of-two UE8M0 ceiling scales ``ceil_pow2(amax / 448)`` matching ``b12x``.
    """
    shape = x_fp32.shape
    k = shape[-1]
    if k % 32 != 0:
        raise ValueError(f"MXFP8 K=32 quantization requires K % 32 == 0, got {k}")
    blocked = x_fp32.float().reshape(*shape[:-1], k // 32, 32)
    amax = blocked.abs().amax(dim=-1)
    ratio = (amax / 448.0).clamp_min(2.0 ** -127)
    exp_f = torch.ceil(torch.log2(ratio))
    scale_u8 = (exp_f + 127.0).clamp(0.0, 254.0).to(torch.uint8)
    scale_u8 = torch.where(amax == 0.0, torch.zeros_like(scale_u8), scale_u8)
    scale_f32 = (scale_u8.to(torch.int32) << 23).view(torch.float32)
    safe_scale = torch.where(scale_f32 > 0.0, scale_f32, torch.ones_like(scale_f32))
    q = (blocked / safe_scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.reshape(shape), scale_u8


def block128_fp8_to_mxfp8_k32(
    weight_fp8: torch.Tensor,
    scale_inv: torch.Tensor,
    *,
    block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert native Ling-3.3 block-128 FP8 weight to MXFP8 ``(E4M3, UE8M0 K/32)``."""
    return quantize_fp32_to_mxfp8_k32(dequantize_block128_fp8(weight_fp8, scale_inv, block_size=block_size))


@weight_container(("gate", "up", "down"))
@dataclass(frozen=True)
class DenseMLPWeights:
    gate: object        # fused gate_up when up is None, or gate
    up: object | None   # None when gate holds fused [gate_proj; up_proj]
    down: object
    swiglu_limit: float | None = None


@weight_container(("router", "expert_bias", "experts", "shared", "ep_rank"))
@dataclass(frozen=True)
class MoEWeights:
    router: torch.Tensor           # [512, 4096] BF16 (promoted to FP32 in router)
    expert_bias: torch.Tensor      # [512] FP32
    experts: object                # PreparedExperts (w8a8_mx) or dict for CPU reference
    shared: DenseMLPWeights        # BF16 narrow shared expert (I_local = 160)
    expert_swiglu_limit: float | None = None
    ep_world: int = 1
    ep_rank: torch.Tensor | None = None  # [1] int32 persistent rank tensor (AOT rank-invariant)
    ep_contiguous: bool = False


@weight_container(("attention", "mlp", "input_layernorm", "post_attention_layernorm"))
@dataclass(frozen=True)
class LayerWeights:
    layer_idx: int
    kind: str  # "kda" | "csa"
    attention: dict[str, object]
    mlp: DenseMLPWeights | MoEWeights
    input_layernorm: torch.Tensor
    post_attention_layernorm: torch.Tensor


@dataclass(frozen=True)
class Ling33ModelWeights:
    """One tensor-parallel rank's complete Ling-3.3-flash weight bundle + optional WARMIND DUO sidecar."""

    config: Ling33Config
    shard: TensorParallelShard
    embedding: torch.Tensor            # [157184, 4096] BF16 (host-mapped when host_embedding=True)
    norm: torch.Tensor                 # [4096] BF16
    lm_head: object                    # [157184 // world, 4096] BF16 tensor or BF12CSRLinearWeight
    layers: tuple[LayerWeights, ...]   # 72 layers (63 KDA + 9 CSA)
    vision: Ling33VisionWeights | None = None
    steering: SteeringSidecarV2 | None = None
    draft: Any = None
    host_embedding_owner: object | None = None
    allocated_bytes: int = 0

    @property
    def head(self):
        return self.lm_head


def load_steering_sidecar(
    path: str | Path,
    device: torch.device | str,
    *,
    config: Ling33Config | None = None,
) -> SteeringSidecarV2:
    """Load and validate a WARMIND DUO Schema-v2 steering sidecar for Ling-3.3-flash (72L, H=4096)."""
    cfg = Ling33Config() if config is None else config
    return SteeringSidecarV2.load(
        path,
        torch.device(device),
        hidden_size=cfg.hidden_size,
        layer_count=cfg.num_hidden_layers,
        label="ling33",
    )


class _ShardReader:
    """Safetensors shard reader keeping all 53 shard mmaps open (53 FDs) for zero reopen churn."""

    def __init__(self, snapshot: Path, *, max_open: int = 64):
        self.snapshot = Path(snapshot)
        self.weight_map: dict[str, str] = json.loads(
            (self.snapshot / "model.safetensors.index.json").read_text()
        )["weight_map"]
        self._handles: dict[str, Any] = {}
        self._order: list[str] = []
        self._max_open = max_open

    def _open(self, shard_name: str):
        from safetensors import safe_open

        h = self._handles.get(shard_name)
        if h is not None:
            return h
        if len(self._order) >= self._max_open:
            evict = self._order.pop(0)
            self._handles.pop(evict, None)
        h = safe_open(str(self.snapshot / shard_name), framework="pt", device="cpu")
        self._handles[shard_name] = h
        self._order.append(shard_name)
        return h

    def tensor(self, key: str) -> torch.Tensor:
        return self._open(self.weight_map[key]).get_tensor(key)

    def slice_rows(self, key: str, r0: int, r1: int) -> torch.Tensor:
        return self._open(self.weight_map[key]).get_slice(key)[r0:r1]

    def slice_cols(self, key: str, c0: int, c1: int) -> torch.Tensor:
        return self._open(self.weight_map[key]).get_slice(key)[:, c0:c1]

    def close(self) -> None:
        self._handles.clear()
        self._order.clear()


def load_ling33_weights(
    snapshot: str | Path,
    shard: TensorParallelShard,
    device: torch.device | str,
    *,
    group=None,
    host_embedding: bool = True,
    host_allocator=None,
    lm_head_quantization: str = "bf12",
    expert_parallel: bool = False,
    expert_parallel_size: int | None = None,
    dcp_world: int = 1,
    steering_sidecar: str | Path | None = None,
    draft_checkpoint: str | Path | None = None,
    vision: bool = False,
    layer_subset: tuple[int, ...] | None = None,
    use_persistent: bool = True,
) -> Ling33ModelWeights:
    """Stream Ling-3.3-flash checkpoint weights for one TP rank onto ``device`` (zero transient leaks).

    Applies all SM120 precision-preserving layout choices:
      - Routed MoE (68L, 512E, I_local=160): Block-128 FP8 -> MXFP8 (UE8M0, K=32) with
        exact cross-boundary scale slicing + per-layer post-SiLU ``swiglu_limit=10`` on layers 64..71.
      - KDA (63L): fused ``qkvfg [5120, 4096]`` MXFP8, ``o_proj [4096, 1024]`` MXFP8,
        ``b_proj [8, 4096]`` BF16, fused ``convolution [3072, 4]`` BF16.
      - CSA (9L): fused ``qkv_a_g_idx [2408, 4096]`` BF16 (``q_a 1536 + kv_a 576 + g_proj 8
        + wk 128 + wk_gate 128 + weights_proj 32``), ``q_b [1536, 1536]`` BF16,
        ``w_kc [8, 128, 512]`` & ``w_vc [8, 512, 128]`` BF16, ``indexer.wq_b [4096, 1536]`` BF16,
        ``dense [4096, 1024]`` MXFP8.
      - Dense MLPs (4L): fused ``gate_up [2560, 4096]`` MXFP8, ``down [4096, 1280]`` MXFP8.
      - Shared Experts (68L): fused ``gate_up [320, 4096]`` BF16, ``down [4096, 160]`` BF16.
      - LM Head (19648x4096): BF16 or opt-in ``bf12`` (BF12-CSR, 74.7 us at M=1).
    """
    from b12x.moe import fused_moe
    from b12x.moe.fused_moe.source import PackedSourceFormat
    from hyperflare_recipes.components.bf12_csr import pack_bf12_csr_head
    from hyperflare_recipes.components.weights import quantize_bf16_linear_as_mxfp8
    from ignition.preparation.persistent import active_core_storage, persistent_copy, persistent_empty
    from ignition.preparation.tensor_metadata import record_numeric_tensor

    snapshot_path = Path(snapshot)
    dev = torch.device(device)
    cfg = Ling33Config.from_checkpoint(snapshot_path)
    world = shard.world_size
    rank = shard.rank
    alloc = persistent_empty if (use_persistent and active_core_storage() is not None) else torch.empty
    copy_fn = (
        (lambda t: persistent_copy(t.to(device=dev, non_blocking=False)))
        if (use_persistent and active_core_storage() is not None)
        else (lambda t: t.to(device=dev).contiguous())
    )

    prev_threads = torch.get_num_threads()
    if world > 1:
        # Prevent 8 TP ranks from each spawning 96+ OpenMP threads on tiny CPU expert slices.
        torch.set_num_threads(min(2, prev_threads))
    reader = _ShardReader(snapshot_path)

    def _load_dequant_rows(prefix: str, r0: int, r1: int) -> torch.Tensor:
        w = reader.slice_rows(f"{prefix}.weight", r0, r1).to(dev)
        s = reader.tensor(f"{prefix}.weight_scale_inv").to(dev)
        out = dequantize_block128_fp8_slice(w, s, row_start=r0, row_end=r1).to(torch.bfloat16)
        del w, s
        return out

    def _load_dequant_cols(prefix: str, c0: int, c1: int) -> torch.Tensor:
        w = reader.slice_cols(f"{prefix}.weight", c0, c1).to(dev)
        s = reader.tensor(f"{prefix}.weight_scale_inv").to(dev)
        out = dequantize_block128_fp8_slice(w, s, col_start=c0, col_end=c1).to(torch.bfloat16)
        del w, s
        return out

    def _to_mxfp8_linear(bf16_w: torch.Tensor):
        chunk = bf16_w.shape[0] if (bf16_w.shape[0] % 64 == 0 and bf16_w.shape[1] % 128 == 0) else None
        mx = quantize_bf16_linear_as_mxfp8(
            bf16_w, retain_scale_rows=False, allocate=alloc, rows_per_chunk=chunk
        )
        del bf16_w
        return mx

    try:
        # 1. Embedding + Norm + LM Head
        host_owner = None
        if host_embedding:
            emb_cpu = reader.tensor("model.word_embeddings.weight").to(torch.bfloat16).contiguous()
            if dev.type == "cuda":
                if host_allocator is not None:
                    region = host_allocator("embed_tokens.weight", tuple(emb_cpu.shape), emb_cpu.dtype)
                    region.device_view.copy_(emb_cpu)
                    embedding, host_owner = region.device_view, region
                else:
                    from ignition.preparation.storage_views import MappedHostAllocation

                    owner = MappedHostAllocation(tuple(emb_cpu.shape), emb_cpu.dtype, dev)
                    owner.device_view.copy_(emb_cpu)
                    embedding, host_owner = owner.device_view, owner
                del emb_cpu
            else:
                embedding, host_owner = emb_cpu, emb_cpu
        else:
            v_local = cfg.vocab_size // world
            embedding = copy_fn(
                reader.slice_rows("model.word_embeddings.weight", rank * v_local, (rank + 1) * v_local).to(torch.bfloat16)
            )
        norm = copy_fn(reader.tensor("model.norm.weight").to(torch.bfloat16))
        v_local = cfg.vocab_size // world
        lm_head_bf16 = reader.slice_rows("lm_head.weight", rank * v_local, (rank + 1) * v_local).to(dev, dtype=torch.bfloat16).contiguous()
        if lm_head_quantization == "bf12":
            lm_head = pack_bf12_csr_head(lm_head_bf16, group=group)
            del lm_head_bf16
        elif lm_head_quantization == "bf16":
            lm_head = copy_fn(lm_head_bf16)
            del lm_head_bf16
        else:
            raise ValueError(f"unsupported lm_head_quantization: {lm_head_quantization!r}")

        # 2. Layers
        if expert_parallel_size is not None:
            ep_world = int(expert_parallel_size)
        else:
            ep_world = world if (expert_parallel and world > 1) else 1
        if ep_world < 1 or world % ep_world != 0 or cfg.num_experts % ep_world != 0:
            raise ValueError(
                f"invalid expert_parallel_size={ep_world} for world={world}, num_experts={cfg.num_experts}"
            )
        ep_tp = world // ep_world
        if cfg.moe_intermediate_size % ep_tp != 0:
            raise ValueError(
                f"moe_intermediate_size ({cfg.moe_intermediate_size}) not divisible by ep_tp ({ep_tp})"
            )
        use_ep = ep_world > 1
        ep_rank = rank // ep_tp
        ep_tp_rank = rank % ep_tp
        local_heads = cfg.num_attention_heads // world
        width = local_heads * KDA_HEAD_DIM
        local_num_experts = cfg.num_experts // ep_world
        local_moe_i = cfg.moe_intermediate_size // ep_tp
        local_shared_i = cfg.moe_shared_expert_intermediate_size // world
        local_dense_i = cfg.intermediate_size // world
        h0, h1 = rank * local_heads, (rank + 1) * local_heads
        w0, w1 = rank * width, (rank + 1) * width
        m0, m1 = ep_tp_rank * local_moe_i, (ep_tp_rank + 1) * local_moe_i
        s0, s1 = rank * local_shared_i, (rank + 1) * local_shared_i
        d0, d1 = rank * local_dense_i, (rank + 1) * local_dense_i

        # Replicate CSA q_b_proj, w_kc, w_vc across each DCP group (e.g. 32 heads per switch)
        # to eliminate head_gather completely AND expand 512 -> 128 before lse_combine (3.3x faster)!
        dcp_w = int(dcp_world)
        if dcp_w > 1 and world % dcp_w == 0:
            dcp_heads = local_heads * dcp_w
            dh0 = (rank // dcp_w) * dcp_heads
            dh1 = dh0 + dcp_heads
        else:
            dh0, dh1 = h0, h1

        from hyperflare_recipes.components.bvt_moe import detect_bvt_checkpoint

        bvt_source = detect_bvt_checkpoint(
            snapshot_path,
            expected_layers=tuple(range(cfg.first_k_dense_replace, cfg.num_hidden_layers)),
            world_size=world,
        )
        target_layers = tuple(range(cfg.num_hidden_layers)) if layer_subset is None else tuple(layer_subset)
        moe_src = fused_moe.PackedSource(format=PackedSourceFormat.MXFP8_E8M0_K32, w13_layout="w13")
        moe_geom = fused_moe.MoEGeometry(
            num_experts=local_num_experts, hidden_size=cfg.hidden_size, intermediate_size=local_moe_i
        )

        layers_out: list[LayerWeights] = []
        for idx in target_layers:
            pfx = f"model.layers.{idx}"
            in_norm = copy_fn(reader.tensor(f"{pfx}.input_layernorm.weight").to(torch.bfloat16))
            post_norm = copy_fn(reader.tensor(f"{pfx}.post_attention_layernorm.weight").to(torch.bfloat16))

            if cfg.is_csa_layer(idx):
                kind = "csa"
                ap = f"{pfx}.attention"
                q_a = _load_dequant_rows(f"{ap}.q_a_proj", 0, cfg.q_lora_rank)
                kv_a = _load_dequant_rows(f"{ap}.kv_a_proj_with_mqa", 0, cfg.kv_lora_rank + cfg.qk_rope_head_dim)
                g_p = reader.slice_rows(f"{ap}.g_proj.weight", h0, h1).to(dev, dtype=torch.bfloat16)
                wk = reader.tensor(f"{ap}.indexer.wk.weight").to(dev, dtype=torch.bfloat16)
                wk_gate = reader.tensor(f"{ap}.indexer.wk_gate.weight").to(dev, dtype=torch.bfloat16)
                w_proj = reader.tensor(f"{ap}.indexer.weights_proj.weight").to(dev, dtype=torch.bfloat16)
                fused_in = copy_fn(torch.cat([q_a, kv_a, g_p, wk, wk_gate, w_proj], dim=0))
                del q_a, kv_a, g_p, wk, wk_gate, w_proj

                qb_r0, qb_r1 = dh0 * cfg.qk_head_dim, dh1 * cfg.qk_head_dim
                q_b = copy_fn(_load_dequant_rows(f"{ap}.q_b_proj", qb_r0, qb_r1))
                dense_mx = _to_mxfp8_linear(_load_dequant_cols(f"{ap}.dense", w0, w1))

                attn_w: dict[str, object] = {
                    "qkv_a_g_idx": fused_in,
                    "q_a_layernorm": copy_fn(reader.tensor(f"{ap}.q_a_layernorm.weight").to(torch.bfloat16)),
                    "kv_a_layernorm": copy_fn(reader.tensor(f"{ap}.kv_a_layernorm.weight").to(torch.bfloat16)),
                    "q_b_proj": q_b,
                    "w_kc": copy_fn(reader.slice_rows(f"{ap}.w_kc", dh0, dh1).to(torch.bfloat16)),
                    "w_vc": copy_fn(reader.slice_rows(f"{ap}.w_vc", dh0, dh1).to(torch.bfloat16)),
                    "dense": dense_mx,
                    "indexer.wq_b": copy_fn(reader.tensor(f"{ap}.indexer.wq_b.weight").to(torch.bfloat16)),
                    "indexer.wk_gate_ape": copy_fn(reader.tensor(f"{ap}.indexer.wk_gate_ape").to(torch.bfloat16)),
                    "indexer.k_norm.weight": copy_fn(reader.tensor(f"{ap}.indexer.k_norm.weight").to(torch.bfloat16)),
                    "indexer.k_norm.bias": copy_fn(reader.tensor(f"{ap}.indexer.k_norm.bias").to(torch.bfloat16)),
                }
            else:
                kind = "kda"
                ap = f"{pfx}.attention"
                qkvfg_bf16 = torch.cat(
                    [
                        _load_dequant_rows(f"{ap}.q_proj", w0, w1),
                        _load_dequant_rows(f"{ap}.k_proj", w0, w1),
                        _load_dequant_rows(f"{ap}.v_proj", w0, w1),
                        _load_dequant_rows(f"{ap}.f_proj", w0, w1),
                        _load_dequant_rows(f"{ap}.g_proj", w0, w1),
                    ],
                    dim=0,
                )
                qkvfg_mx = _to_mxfp8_linear(qkvfg_bf16)
                o_proj_mx = _to_mxfp8_linear(_load_dequant_cols(f"{ap}.o_proj", w0, w1))
                conv_w = copy_fn(
                    torch.cat(
                        [
                            reader.slice_rows(f"{ap}.q_conv1d.weight", w0, w1).squeeze(1),
                            reader.slice_rows(f"{ap}.k_conv1d.weight", w0, w1).squeeze(1),
                            reader.slice_rows(f"{ap}.v_conv1d.weight", w0, w1).squeeze(1),
                        ],
                        dim=0,
                    ).to(torch.bfloat16)
                )
                attn_w = {
                    "qkvfg": qkvfg_mx,
                    "b_proj": copy_fn(reader.slice_rows(f"{ap}.b_proj.weight", h0, h1).to(torch.bfloat16)),
                    "o_proj": o_proj_mx,
                    "convolution": conv_w,
                    "A_log": copy_fn(reader.slice_rows(f"{ap}.A_log", h0, h1).to(torch.float32)),
                    "dt_bias": copy_fn(reader.slice_rows(f"{ap}.dt_bias", w0, w1).to(torch.float32)),
                    "o_norm": copy_fn(reader.tensor(f"{ap}.o_norm.weight").to(torch.bfloat16)),
                }

            mp = f"{pfx}.mlp"
            if not cfg.is_moe_layer(idx):
                gu_bf16 = torch.cat(
                    [
                        _load_dequant_rows(f"{mp}.gate_proj", d0, d1),
                        _load_dequant_rows(f"{mp}.up_proj", d0, d1),
                    ],
                    dim=0,
                )
                mlp_w: DenseMLPWeights | MoEWeights = DenseMLPWeights(
                    gate=_to_mxfp8_linear(gu_bf16),
                    up=None,
                    down=_to_mxfp8_linear(_load_dequant_cols(f"{mp}.down_proj", d0, d1)),
                    swiglu_limit=cfg.shared_expert_swiglu_limits[idx],
                )
            else:
                # Narrow shared expert kept in BF16 (0.36 GiB/rank, hidden behind ConcurrentSharedExpert)
                sh_gu = copy_fn(
                    torch.cat(
                        [
                            _load_dequant_rows(f"{mp}.shared_experts.gate_proj", s0, s1),
                            _load_dequant_rows(f"{mp}.shared_experts.up_proj", s0, s1),
                        ],
                        dim=0,
                    )
                )
                sh_dn = copy_fn(_load_dequant_cols(f"{mp}.shared_experts.down_proj", s0, s1))
                shared_w = DenseMLPWeights(
                    gate=sh_gu, up=None, down=sh_dn, swiglu_limit=cfg.shared_expert_swiglu_limits[idx]
                )

                exp_lim = cfg.expert_swiglu_limits[idx]
                ep_is_contiguous = False
                if bvt_source is not None:
                    from hyperflare_recipes.components.bvt_moe import load_bvt_pair8k_layer

                    prepared_experts = load_bvt_pair8k_layer(
                        bvt_source,
                        layer=idx,
                        tp_rank=rank,
                        world_size=world,
                        device=dev,
                        num_experts=local_num_experts,
                        top_k=cfg.num_experts_per_tok,
                        hidden_size=cfg.hidden_size,
                        local_intermediate_size=local_moe_i,
                        global_intermediate_size=cfg.moe_intermediate_size,
                        default_swiglu_limit=0.0 if exp_lim is None else float(exp_lim),
                    )
                    ep_is_contiguous = use_ep
                else:
                    # Routed experts: batched GPU conversion (~15x faster than per-expert calls).
                    # Under interleaved EP (use_ep=True), rank r owns experts {e : e % world == r}
                    # at full intermediate width I=1280 so all 8 router groups are balanced per GPU
                    # AND scale tensors lose all 128-row padding (-1.28 GiB/rank).
                    # fused_moe.prepare_weights retains w13_q and w2_q directly, so allocate them via alloc!
                    w13_q = alloc((local_num_experts, 2 * local_moe_i, cfg.hidden_size), dtype=torch.float8_e4m3fn, device=dev)
                    sf13 = torch.empty((local_num_experts, 2 * local_moe_i, cfg.hidden_size // 32), dtype=torch.uint8, device=dev)
                    w2_q = alloc((local_num_experts, cfg.hidden_size, local_moe_i), dtype=torch.float8_e4m3fn, device=dev)
                    sf2 = torch.empty((local_num_experts, cfg.hidden_size, local_moe_i // 32), dtype=torch.uint8, device=dev)

                    # Precompute exact row/col block-128 scale index maps for slice [m0:m1]
                    br0, br1 = m0 // 128, (m1 - 1) // 128 + 1
                    row_idx_128 = torch.arange(m0, m1, device=dev) // 128 - br0
                    col_idx_128 = torch.arange(0, cfg.hidden_size, device=dev) // 128
                    d_row_idx_128 = col_idx_128
                    d_col_idx_128 = row_idx_128

                    # b12x w13_layout="w13": first half [:I] is UP, second half [I:] is GATE!
                    chunk_e = 16 if use_ep else 64
                    pin = dev.type == "cuda"
                    u_cpu = torch.empty((chunk_e, local_moe_i, cfg.hidden_size), dtype=torch.float8_e4m3fn, pin_memory=pin)
                    g_cpu = torch.empty((chunk_e, local_moe_i, cfg.hidden_size), dtype=torch.float8_e4m3fn, pin_memory=pin)
                    d_cpu = torch.empty((chunk_e, cfg.hidden_size, local_moe_i), dtype=torch.float8_e4m3fn, pin_memory=pin)
                    n_s_r = br1 - br0
                    n_s_k = cfg.hidden_size // 128
                    us_cpu = torch.empty((chunk_e, n_s_r, n_s_k), dtype=torch.float32, pin_memory=pin)
                    gs_cpu = torch.empty((chunk_e, n_s_r, n_s_k), dtype=torch.float32, pin_memory=pin)
                    ds_cpu = torch.empty((chunk_e, n_s_k, n_s_r), dtype=torch.float32, pin_memory=pin)
                    for loc_e0 in range(0, local_num_experts, chunk_e):
                        loc_e1 = min(loc_e0 + chunk_e, local_num_experts)
                        cnt = loc_e1 - loc_e0
                        for k_i, loc_e in enumerate(range(loc_e0, loc_e1)):
                            e = (loc_e * ep_world + ep_rank) if use_ep else loc_e
                            u_cpu[k_i].copy_(reader.slice_rows(f"{mp}.experts.{e}.up_proj.weight", m0, m1))
                            us_cpu[k_i].copy_(reader.tensor(f"{mp}.experts.{e}.up_proj.weight_scale_inv")[br0:br1])
                            g_cpu[k_i].copy_(reader.slice_rows(f"{mp}.experts.{e}.gate_proj.weight", m0, m1))
                            gs_cpu[k_i].copy_(reader.tensor(f"{mp}.experts.{e}.gate_proj.weight_scale_inv")[br0:br1])
                            d_cpu[k_i].copy_(reader.slice_cols(f"{mp}.experts.{e}.down_proj.weight", m0, m1))
                            ds_cpu[k_i].copy_(reader.tensor(f"{mp}.experts.{e}.down_proj.weight_scale_inv")[:, br0:br1])

                        u_w = u_cpu[:cnt].to(dev, non_blocking=False)
                        u_s = us_cpu[:cnt].to(dev, non_blocking=False)
                        u_f32 = u_w.to(torch.float32) * u_s[:, row_idx_128][:, :, col_idx_128]
                        uq, usf = quantize_fp32_to_mxfp8_k32(u_f32)
                        w13_q[loc_e0:loc_e1, :local_moe_i].copy_(uq)
                        sf13[loc_e0:loc_e1, :local_moe_i].copy_(usf)
                        del u_w, u_s, u_f32, uq, usf

                        g_w = g_cpu[:cnt].to(dev, non_blocking=False)
                        g_s = gs_cpu[:cnt].to(dev, non_blocking=False)
                        g_f32 = g_w.to(torch.float32) * g_s[:, row_idx_128][:, :, col_idx_128]
                        gq, gsf = quantize_fp32_to_mxfp8_k32(g_f32)
                        w13_q[loc_e0:loc_e1, local_moe_i:].copy_(gq)
                        sf13[loc_e0:loc_e1, local_moe_i:].copy_(gsf)
                        del g_w, g_s, g_f32, gq, gsf

                        d_w = d_cpu[:cnt].to(dev, non_blocking=False)
                        d_s = ds_cpu[:cnt].to(dev, non_blocking=False)
                        d_f32 = d_w.to(torch.float32) * d_s[:, d_row_idx_128][:, :, d_col_idx_128]
                        dq, dsf = quantize_fp32_to_mxfp8_k32(d_f32)
                        w2_q[loc_e0:loc_e1].copy_(dq)
                        sf2[loc_e0:loc_e1].copy_(dsf)
                        del d_w, d_s, d_f32, dq, dsf
                        if dev.type == "cuda":
                            torch.cuda.synchronize(dev)
                    del u_cpu, g_cpu, d_cpu, us_cpu, gs_cpu, ds_cpu

                    exp_lim = cfg.expert_swiglu_limits[idx]
                    act_spec = fused_moe.ActivationSpec(
                        mode="a8",
                        nonlinearity="silu",
                        io_dtype=torch.bfloat16,
                        swiglu_limit=exp_lim,
                        swiglu_clamp_after_silu=(exp_lim is not None),
                    )
                    wp = fused_moe.plan_weights(source=moe_src, activation=act_spec, geometry=moe_geom)
                    prepared_experts = fused_moe.prepare_weights(
                        plan=wp,
                        weights=fused_moe.PackedWeights(
                            w13=w13_q, w2=w2_q, w13_block_scales=sf13, w2_block_scales=sf2
                        ),
                        allocate=alloc,
                    )
                    del w13_q, w2_q, sf13, sf2

                layer_ep_rank = None
                if use_ep:
                    layer_ep_rank = copy_fn(torch.tensor([ep_rank], dtype=torch.int32))
                    record_numeric_tensor(layer_ep_rank)

                mlp_w = MoEWeights(
                    router=copy_fn(reader.tensor(f"{mp}.gate.weight").to(torch.bfloat16)),
                    expert_bias=copy_fn(reader.tensor(f"{mp}.gate.expert_bias").to(torch.float32)),
                    experts=prepared_experts,
                    shared=shared_w,
                    expert_swiglu_limit=exp_lim,
                    ep_world=ep_world,
                    ep_rank=layer_ep_rank,
                    ep_contiguous=ep_is_contiguous,
                )

            layers_out.append(
                LayerWeights(
                    layer_idx=idx,
                    kind=kind,
                    attention=attn_w,
                    mlp=mlp_w,
                    input_layernorm=in_norm,
                    post_attention_layernorm=post_norm,
                )
            )
            if (idx + 1) % 8 == 0:
                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

        vision_w = None
        if vision:
            v_blocks = []
            for b_idx in range(cfg.vision.depth):
                bp = f"model.visual.blocks.{b_idx}"
                v_blocks.append({
                    k: copy_fn(reader.tensor(f"{bp}.{k}").to(torch.bfloat16))
                    for k in (
                        "norm1.weight", "norm1.bias",
                        "attn.qkv.weight", "attn.qkv.bias",
                        "attn.proj.weight", "attn.proj.bias",
                        "norm2.weight", "norm2.bias",
                        "mlp.linear_fc1.weight", "mlp.linear_fc1.bias",
                        "mlp.linear_fc2.weight", "mlp.linear_fc2.bias",
                    )
                })
            patch_w = reader.tensor("model.visual.patch_embed.proj.weight").to(torch.bfloat16).reshape(cfg.vision.hidden_size, -1)
            vision_w = Ling33VisionWeights(
                patch_weight=copy_fn(patch_w),
                patch_bias=copy_fn(reader.tensor("model.visual.patch_embed.proj.bias").to(torch.bfloat16)),
                pos_embed=copy_fn(reader.tensor("model.visual.pos_embed.weight").to(torch.bfloat16)),
                blocks=tuple(v_blocks),
                merger_norm_weight=copy_fn(reader.tensor("model.visual.merger.norm.weight").to(torch.bfloat16)),
                merger_norm_bias=copy_fn(reader.tensor("model.visual.merger.norm.bias").to(torch.bfloat16)),
                proj0_weight=copy_fn(reader.tensor("linear_proj.0.weight").to(torch.bfloat16)),
                proj0_bias=copy_fn(reader.tensor("linear_proj.0.bias").to(torch.bfloat16)),
                proj2_weight=copy_fn(reader.tensor("linear_proj.2.weight").to(torch.bfloat16)),
                proj2_bias=copy_fn(reader.tensor("linear_proj.2.bias").to(torch.bfloat16)),
            )

        steering = (
            load_steering_sidecar(steering_sidecar, dev, config=cfg)
            if steering_sidecar is not None
            else None
        )
        draft_w = None
        if draft_checkpoint is not None:
            from .dspark_weights import load_ling33_dspark_weights

            draft_w = load_ling33_dspark_weights(
                draft_checkpoint,
                shard,
                dev,
                online_mxfp8_experts=True,
                fp8_markov=True,
                sharded_markov=(world > 1),
                use_persistent=use_persistent,
            )
            cfg = replace(cfg, draft=draft_w.config)
        allocated = int(torch.cuda.memory_allocated(dev)) if dev.type == "cuda" else 0
        return Ling33ModelWeights(
            config=cfg,
            shard=shard,
            embedding=embedding,
            norm=norm,
            lm_head=lm_head,
            layers=tuple(layers_out),
            vision=vision_w,
            steering=steering,
            draft=draft_w,
            host_embedding_owner=host_owner,
            allocated_bytes=allocated,
        )
    finally:
        reader.close()
        torch.set_num_threads(prev_threads)


def estimate_rank_weight_bytes(
    world_size: int = 8,
    *,
    vision: bool = True,
    host_embedding: bool = True,
    bf16_shared_experts: bool = True,
) -> dict[str, int]:
    """Exact per-rank VRAM weight byte breakdown for Ling-3.3-flash at ``TP = world_size``."""
    assert NUM_ATTENTION_HEADS % world_size == 0
    assert MOE_INTERMEDIATE_SIZE % world_size == 0
    assert DENSE_INTERMEDIATE_SIZE % world_size == 0
    assert VOCAB_SIZE % world_size == 0

    local_heads = NUM_ATTENTION_HEADS // world_size
    local_moe_i = MOE_INTERMEDIATE_SIZE // world_size
    local_shared_i = SHARED_EXPERT_INTERMEDIATE_SIZE // world_size
    local_dense_i = DENSE_INTERMEDIATE_SIZE // world_size
    local_vocab = VOCAB_SIZE // world_size

    n_moe = NUM_LAYERS - 4  # 68
    n_kda = 63
    n_csa = 9

    routed_codes = n_moe * NUM_EXPERTS * 3 * HIDDEN_SIZE * local_moe_i
    fc1_half_rows = ((local_moe_i + 127) // 128) * 128
    fc2_k_groups = ((local_moe_i // 32 + 3) // 4) * 4
    routed_scales = n_moe * NUM_EXPERTS * (2 * fc1_half_rows * (HIDDEN_SIZE // 32) + HIDDEN_SIZE * fc2_k_groups)
    routed_bytes = routed_codes + routed_scales

    dense_bytes = 4 * 3 * HIDDEN_SIZE * local_dense_i * 33 // 32
    shared_bpe_num, shared_bpe_den = (2, 1) if bf16_shared_experts else (33, 32)
    shared_bytes = n_moe * 3 * HIDDEN_SIZE * local_shared_i * shared_bpe_num // shared_bpe_den

    width = local_heads * 128
    kda_proj_bytes = n_kda * 6 * width * HIDDEN_SIZE * 33 // 32
    kda_aux_bytes = n_kda * (local_heads * HIDDEN_SIZE * 2 + 3 * width * 4 * 2 + local_heads * 4 + width * 4 + 128 * 2)

    csa_mxfp8 = n_csa * (HIDDEN_SIZE * width) * 33 // 32
    csa_bf16 = n_csa * (
        (1536 + 576 + local_heads + 128 + 128 + 32) * HIDDEN_SIZE
        + local_heads * 192 * 1536
        + 2 * local_heads * 128 * 512
        + 4096 * 1536 + 4 * 128 + 2 * 128 + 1536 + 512
    ) * 2

    router_norm_bytes = n_moe * (NUM_EXPERTS * HIDDEN_SIZE * 2 + NUM_EXPERTS * 4) + (2 * NUM_LAYERS + 1) * HIDDEN_SIZE * 2
    lm_head_bytes = local_vocab * HIDDEN_SIZE * 2
    embed_bytes = 0 if host_embedding else (local_vocab * HIDDEN_SIZE * 2)

    vision_bytes = (
        (
            27 * (3 * 1152 * 1152 + 1152 * 1152 + 2 * 1152 * 4304 + 6 * 1152 + 3 * 1152 + 4304)
            + 1152 * 1536 + 1152 + 2304 * 1152 + 2 * 1152
            + 4096 * 4608 + 4096 + 4096 * 4096 + 4096
        ) * 2
        if vision
        else 0
    )

    total = (
        routed_bytes
        + dense_bytes
        + shared_bytes
        + kda_proj_bytes
        + kda_aux_bytes
        + csa_mxfp8
        + csa_bf16
        + router_norm_bytes
        + lm_head_bytes
        + embed_bytes
        + vision_bytes
    )
    return {
        "routed_moe": routed_bytes,
        "dense_and_shared": dense_bytes + shared_bytes,
        "kda_attention": kda_proj_bytes + kda_aux_bytes,
        "csa_attention": csa_mxfp8 + csa_bf16,
        "routers_and_norms": router_norm_bytes,
        "lm_head_and_embed": lm_head_bytes + embed_bytes,
        "vision": vision_bytes,
        "total": total,
    }


__all__ = [
    "DenseMLPWeights",
    "LayerWeights",
    "Ling33ModelWeights",
    "MoEWeights",
    "block128_fp8_to_mxfp8_k32",
    "dequantize_block128_fp8",
    "dequantize_block128_fp8_slice",
    "estimate_rank_weight_bytes",
    "load_ling33_weights",
    "load_steering_sidecar",
    "quantize_fp32_to_mxfp8_k32",
]