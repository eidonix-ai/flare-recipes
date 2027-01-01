# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU unit tests for GLM-5.4 BVT prefill skip-zero-scatter and persistent decode FFN."""

from __future__ import annotations

from dataclasses import replace
import pickle
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from b12x._lib.utils.device import track_capture_min_compute_sms
from b12x.gemm.blockscaled._linear import MXFP8LinearWeight
from b12x.quantization import mxfp8
from ignition.preparation.aot import aot_forward, bind_device
from ignition.preparation.forward_metadata import dumps as fm_dumps, loads as fm_loads

from hyperflare_recipes.components import persistent_decode as pd_mod
from hyperflare_recipes.components.persistent_decode import (
    BVT_DECODE_FFN_TUNING,
    BvtDecodeFfnPlanConfig,
    BvtDecodeFfnPlanQuery,
    EPILOGUE_POST_ONLY,
    PreparedBvtDecodeFfn,
    bvt_decode_ffn_min_all_reduce_tokens,
    inspect_bvt_decode_ffn,
)
from hyperflare_recipes.components.weights import MLPWeights
from hyperflare_recipes.recipes.glm54 import moe as glm54_moe_mod


class _FakeCudaTensor(torch.Tensor):
    """CPU-backed tensor subclass reporting a synthetic CUDA device for CPU contract tests."""

    @staticmethod
    def __new__(cls, data: torch.Tensor, cuda_index: int = 0):
        t = torch.Tensor._make_subclass(cls, data, require_grad=False)
        t._fake_device = torch.device("cuda", int(cuda_index))
        return t

    @property
    def is_cuda(self) -> bool:
        return True

    @property
    def device(self) -> torch.device:
        return self._fake_device

    def permute(self, *dims):
        return _FakeCudaTensor(
            torch.Tensor.permute(self.as_subclass(torch.Tensor), *dims),
            self._fake_device.index,
        )

    def contiguous(self, *args, **kwargs):
        return _FakeCudaTensor(
            torch.Tensor.contiguous(self.as_subclass(torch.Tensor), *args, **kwargs),
            self._fake_device.index,
        )

    def view(self, *shape):
        return _FakeCudaTensor(
            torch.Tensor.view(self.as_subclass(torch.Tensor), *shape),
            self._fake_device.index,
        )


def _fake_cuda(shape, dtype, cuda_index: int = 0) -> _FakeCudaTensor:
    return _FakeCudaTensor(torch.zeros(shape, dtype=dtype), cuda_index=cuda_index)


def _make_fake_mxfp8_linear(
    out_features: int,
    in_features: int,
    *,
    cuda_index: int = 0,
    padded_in: int | None = None,
) -> MXFP8LinearWeight:
    values = _fake_cuda((out_features, in_features), torch.float8_e4m3fn, cuda_index=cuda_index)
    m_tiles = (out_features + 127) // 128
    k_tiles = (in_features + 127) // 128
    scale_mma_base = _fake_cuda((1, m_tiles, k_tiles, 32, 4, 4), torch.uint8, cuda_index=cuda_index)
    scale_mma = scale_mma_base.permute(3, 4, 1, 5, 2, 0)
    enc = SimpleNamespace(values=values, scale_rows=None, scale_mma=scale_mma)
    return MXFP8LinearWeight(
        enc,
        in_features,
        in_features if padded_in is None else padded_in,
        out_features,
    )


def _make_fake_channel(
    *,
    world_size: int = 4,
    rank: int = 0,
    eager_buffer_bytes: int = 512 * 6144 * 2,
    plain_payload_ready_region_packs: int = 1024,
):
    state = SimpleNamespace(
        eager_tables=(0x100000, 0x200000),
        signal_table_address=0x300000,
        eager_buffer_bytes=eager_buffer_bytes,
        plain_payload_ready_region_packs=plain_payload_ready_region_packs,
        device_slot_selection=False,
        slot_bias=0,
        eager_slot=0,
    )
    ext = SimpleNamespace(_state=lambda _ptr: state)
    ch = SimpleNamespace(
        world_size=world_size,
        rank=rank,
        _ext=ext,
        _ptr=1,
    )
    return ch


def _make_fake_bvt_attachment(
    *,
    hidden: int = 6144,
    inter_local: int = 512,
    num_experts: int = 256,
    top_k: int = 8,
    cuda_index: int = 0,
    tile_layout: str = "hyb_n32k64",
    sign_xor_mode: str = "hash_msb_d2",
    w1_sign_xor_mode: str | None = None,
    w2_sign_xor_mode: str | None = None,
    w1_rates: tuple[int, ...] = (0, 1, 3, 5, 6, 7),
    w2_rates: tuple[int, ...] = (0, 1, 3, 5, 6, 7),
    separate_w2_lut: bool = False,
    lut_entries: int = 4096,
):
    w1_r = torch.tensor(
        [w1_rates[i % len(w1_rates)] for i in range(num_experts)], dtype=torch.uint8
    )
    w2_r = torch.tensor(
        [w2_rates[i % len(w2_rates)] for i in range(num_experts)], dtype=torch.uint8
    )
    eff_w1_xor = sign_xor_mode if w1_sign_xor_mode is None else w1_sign_xor_mode
    eff_w2_xor = sign_xor_mode if w2_sign_xor_mode is None else w2_sign_xor_mode
    p8_moe = SimpleNamespace(
        is_bvt_pair8k=True,
        tile_layout=tile_layout,
        alphabet="e4m3",
        lut_entries=lut_entries,
        per_rate_lut=False,
        w2_output_h512_fused=False,
        apply_h128_in=True,
        apply_h128_mid=True,
        gated=True,
        activation="silu",
        sign_xor_mode=sign_xor_mode,
        w1_sign_xor_mode=eff_w1_xor,
        w2_sign_xor_mode=eff_w2_xor,
        rate_k_step=(3, 4, 5, 6, 7, 8),
        rate_s_bits=(11, 11, 11, 10, 9, 8),
        w1_codes=_fake_cuda((1024,), torch.uint8, cuda_index=cuda_index),
        w1_expert_offsets=_fake_cuda((num_experts + 1,), torch.int64, cuda_index=cuda_index),
        w1_expert_rates=_FakeCudaTensor(w1_r, cuda_index=cuda_index),
        w1_row_scales=_fake_cuda((num_experts, 2 * inter_local), torch.float16, cuda_index=cuda_index),
        w2_codes=_fake_cuda((1024,), torch.uint8, cuda_index=cuda_index),
        w2_expert_offsets=_fake_cuda((num_experts + 1,), torch.int64, cuda_index=cuda_index),
        w2_expert_rates=_FakeCudaTensor(w2_r, cuda_index=cuda_index),
        w2_row_scales=_fake_cuda((num_experts, hidden), torch.float16, cuda_index=cuda_index),
        lut_u16=_fake_cuda((lut_entries,), torch.uint16, cuda_index=cuda_index),
        w2_lut_u16=(
            _fake_cuda((4096,), torch.uint16, cuda_index=cuda_index) if separate_w2_lut else None
        ),
    )
    prog_spec = SimpleNamespace(
        is_bvt_pair8k=True,
        tile_layout=tile_layout,
        alphabet="e4m3",
        lut_entries=lut_entries,
        per_rate_lut=False,
        apply_h128_in=True,
        apply_h128_mid=True,
        gated=True,
        activation="silu",
        sign_xor_mode=sign_xor_mode,
        w1_sign_xor_mode=eff_w1_xor,
        w2_sign_xor_mode=eff_w2_xor,
    )
    contract = SimpleNamespace(
        num_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inter_local,
        top_k=top_k,
        device=torch.device("cuda", cuda_index),
    )
    attachment = SimpleNamespace(
        runtime=p8_moe,
        contract=contract,
        backend=SimpleNamespace(identity="bvt_pair_e4m3_v1", package="b12x"),
        options=SimpleNamespace(identity="default"),
        token="tok0",
        resident_nbytes=4096,
        program_spec=lambda: prog_spec,
    )
    return attachment


def _fake_compile_bvt_ffn(
    ordinal=0,
    *,
    sign_xor_mode="hash_msb_d2",
    w1_sign_xor_mode="hash_msb_d2",
    w2_sign_xor_mode="hash_msb_d2",
    allow_dual2_w1=False,
    allow_dual2_w2=False,
    allow_dual2_hi_w1=False,
    allow_dual2_hi_w2=False,
    has_w2_lut=False,
    ffn_only=True,
    use_mhc=False,
    **kwargs,
):
    del (
        ordinal,
        sign_xor_mode,
        w1_sign_xor_mode,
        w2_sign_xor_mode,
        allow_dual2_w1,
        allow_dual2_w2,
        allow_dual2_hi_w1,
        allow_dual2_hi_w2,
        has_w2_lut,
        ffn_only,
        use_mhc,
        kwargs,
    )
    return None


def _fake_layout():
    return SimpleNamespace(sync_bytes=4096, work_bytes=16384, total_bytes=20480)


def test_bvt_decode_ffn_min_all_reduce_tokens():
    assert bvt_decode_ffn_min_all_reduce_tokens(1, 1) == 0
    assert bvt_decode_ffn_min_all_reduce_tokens(64, 8) == 0
    assert bvt_decode_ffn_min_all_reduce_tokens(0, 4) == 0
    # TP4: M<=8 uses 1-shot (1 region/bank); M>8 uses 2-shot rsag (2 regions/bank), 4 banks total.
    assert bvt_decode_ffn_min_all_reduce_tokens(6, 4) == 4 * 1 * 8
    assert bvt_decode_ffn_min_all_reduce_tokens(16, 4) == 4 * 2 * 16
    assert bvt_decode_ffn_min_all_reduce_tokens(24, 4) == 4 * 2 * 32
    assert bvt_decode_ffn_min_all_reduce_tokens(64, 4) == 4 * 2 * 64
    assert bvt_decode_ffn_min_all_reduce_tokens(128, 4) == 4 * 2 * 128
    # TP2: 1-shot across all M<=128 (1 region/bank), 4 banks total.
    assert bvt_decode_ffn_min_all_reduce_tokens(64, 2) == 4 * 1 * 64
    assert bvt_decode_ffn_min_all_reduce_tokens(128, 2) == 4 * 1 * 128


def test_bvt_decode_ffn_tuning_contract_validation():
    q = BvtDecodeFfnPlanQuery(
        hidden_size=6144,
        inter_local=512,
        experts=256,
        top_k=8,
        shared_inter=512,
        world_size=4,
        max_tokens=8,
        wire_mode="bf16",
        mlp_transport="oneshot",
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=True,
        has_valid_tokens=True,
        bias_is_bf16=False,
        swiglu_limit=None,
        num_banks=4,
        bvt_tile_layout="hyb_n32k64",
        bvt_sign_xor_mode="hash_msb_d2",
        bvt_w1_sign_xor_mode="hash_msb_d2",
        bvt_w2_sign_xor_mode="hash_msb_d2",
        bvt_allow_dual2_w1=False,
        bvt_allow_dual2_w2=False,
        bvt_allow_dual2_hi_w1=False,
        bvt_allow_dual2_hi_w2=False,
        bvt_has_w2_lut=False,
        bvt_apply_h128_mid=True,
        bvt_lut_entries=4096,
        bvt_rate_k_step=(3, 4, 5, 6, 7, 8),
        bvt_rate_s_bits=(11, 11, 11, 10, 9, 8),
    )
    BVT_DECODE_FFN_TUNING.validate_query(q, None)
    assert BVT_DECODE_FFN_TUNING.default_config(q, None) == BvtDecodeFfnPlanConfig(
        transport="oneshot", use_pdl=True
    )
    q_rsag = replace(q, max_tokens=32, mlp_transport="rsag")
    assert BVT_DECODE_FFN_TUNING.default_config(q_rsag, None).transport == "rsag"

    with pytest.raises(ValueError):
        BVT_DECODE_FFN_TUNING.validate_query(replace(q, world_size=8), None)
    with pytest.raises(ValueError):
        BVT_DECODE_FFN_TUNING.validate_query(replace(q, mlp_transport="bypass"), None)
    with pytest.raises(ValueError):
        BVT_DECODE_FFN_TUNING.validate_query(replace(q, bvt_tile_layout="n16k128"), None)
    with pytest.raises(ValueError):
        BVT_DECODE_FFN_TUNING.validate_query(replace(q, bvt_allow_dual2_w1=True), None)
    with pytest.raises(ValueError):
        BVT_DECODE_FFN_TUNING.validate_query(replace(q, inter_local=544), None)
    with pytest.raises(ValueError):
        BVT_DECODE_FFN_TUNING.validate_config(q, BvtDecodeFfnPlanConfig(transport="bypass"), None)


def test_inspect_bvt_decode_ffn_positive_and_fail_closed(monkeypatch):
    import b12x.moe.fused_moe.trellismx_p8 as tmx_mod

    cuda0 = torch.device("cuda", 0)
    router = _fake_cuda((256, 6144), torch.bfloat16)
    correction = _fake_cuda((256,), torch.float32)
    shared = MLPWeights(
        gate_up=_make_fake_mxfp8_linear(1024, 6144),
        down=_make_fake_mxfp8_linear(6144, 512),
    )
    att = _make_fake_bvt_attachment()
    experts_obj = SimpleNamespace()
    channel = _make_fake_channel(world_size=4, rank=0, eager_buffer_bytes=512 * 6144 * 2)

    monkeypatch.setattr(pd_mod, "get_active_sm_count", lambda _dev, **_kw: 188)
    monkeypatch.setattr(pd_mod, "_b12x_decode_is_supported", lambda *_a, **_kw: True)
    monkeypatch.setattr(
        pd_mod,
        "_b12x_bvt33_decode_exports",
        lambda: (None, _fake_compile_bvt_ffn, lambda _b, _l: None, lambda **_kw: _fake_layout()),
    )
    monkeypatch.setattr(pd_mod, "_b12x_bvt_decode_exports", pd_mod._b12x_bvt33_decode_exports)
    monkeypatch.setattr(
        tmx_mod,
        "trellismx_p8_attachment",
        lambda obj: SimpleNamespace(require_live=lambda: att) if obj is experts_obj else None,
    )

    def _call(**overrides):
        kwargs = dict(
            router=router,
            experts=experts_obj,
            shared=shared,
            correction=correction,
            tokens=6,
            hidden_size=6144,
            top_k=8,
            score_func="sigmoid",
            renormalize=True,
            routed_scaling_factor=2.5,
            swiglu_limit=None,
            world_size=4,
            rank=0,
            mode="decode",
            runtime=channel,
            device=cuda0,
            has_valid_tokens=True,
        )
        kwargs.update(overrides)
        return inspect_bvt_decode_ffn(**kwargs)

    # Positive baseline: TP=4 M=6 -> bucket 8, 1-shot MLP transport, 4 Lamport banks.
    res = _call()
    assert res is not None
    spec, tensors, got_att = res
    assert got_att is att
    assert spec.compile_max_tokens == 8
    assert spec.mlp_transport == "oneshot"
    assert spec.num_banks == 4
    assert spec.shared_inter == 512
    assert spec.has_valid_tokens is True
    assert tensors["sh_gu_w"] is shared.gate_up.weight.values
    assert tensors["w1_codes"] is att.runtime.w1_codes

    # Positive MidM: TP=4 M=24 -> bucket 32, 2-shot rsag, 4 Lamport banks.
    res_mid = _call(tokens=24)
    assert res_mid is not None
    assert res_mid[0].compile_max_tokens == 32
    assert res_mid[0].mlp_transport == "rsag"
    assert res_mid[0].num_banks == 4

    # Positive TP=1: bypass transport, 1 bank, runtime=None.
    res_tp1 = _call(world_size=1, rank=0, runtime=None)
    assert res_tp1 is not None
    assert res_tp1[0].mlp_transport == "bypass"
    assert res_tp1[0].num_banks == 1

    # Fail-closed checks (single mutation per assertion).
    assert _call(mode="prefill") is None
    assert _call(tokens=129) is None
    assert _call(tokens=65, max_tokens_cap=64) is None
    assert _call(world_size=8) is None
    assert _call(runtime=None) is None
    # Insufficient channel capacity for 4 Lamport banks at M=64 (needs 512 tokens; give 256).
    small_ch = _make_fake_channel(world_size=4, rank=0, eager_buffer_bytes=256 * 6144 * 2)
    assert _call(tokens=64, runtime=small_ch) is None
    # Non-MXFP8 shared expert fails closed.
    bad_shared = MLPWeights(gate_up=_fake_cuda((1024, 6144), torch.bfloat16), down=_fake_cuda((6144, 512), torch.bfloat16))
    assert _call(shared=bad_shared) is None
    # Offloaded experts fail closed.
    assert _call(experts=SimpleNamespace(_is_offloaded_layer_scales=True)) is None

    # Older b12x.decode compile function lacking use_mhc fails closed.
    def _legacy_compile(ordinal=0, *, tile_layout="hyb_n32k64"):
        return None

    monkeypatch.setattr(
        pd_mod,
        "_b12x_bvt_decode_exports",
        lambda: (None, _legacy_compile, lambda _b, _l: None, lambda **_kw: _fake_layout()),
    )
    assert _call() is None


def test_prepared_bvt_decode_ffn_dual2_compile_kwargs_aot_pickle_and_sm_floor(monkeypatch):
    import b12x.moe.fused_moe.trellismx_p8 as tmx_mod

    cuda0 = torch.device("cuda", 0)
    router = _fake_cuda((256, 6144), torch.bfloat16)
    correction = _fake_cuda((256,), torch.float32)
    shared = MLPWeights(
        gate_up=_make_fake_mxfp8_linear(1024, 6144),
        down=_make_fake_mxfp8_linear(6144, 512),
    )
    att = _make_fake_bvt_attachment(
        sign_xor_mode="hash_msb_d2",
        w1_sign_xor_mode="hash_msb_d2",
        w2_sign_xor_mode="pair_msb_swap",
        w1_rates=(0, 1, 3, 5),
        w2_rates=(8, 9, 10, 12),
        separate_w2_lut=True,
    )
    experts_obj = SimpleNamespace()
    monkeypatch.setattr(pd_mod, "get_active_sm_count", lambda _dev, **_kw: 188)
    monkeypatch.setattr(pd_mod, "_b12x_decode_is_supported", lambda *_a, **_kw: True)
    monkeypatch.setattr(
        pd_mod,
        "_b12x_bvt33_decode_exports",
        lambda: (None, _fake_compile_bvt_ffn, lambda _b, _l: None, lambda **_kw: _fake_layout()),
    )
    monkeypatch.setattr(pd_mod, "_b12x_bvt_decode_exports", pd_mod._b12x_bvt33_decode_exports)
    monkeypatch.setattr(
        tmx_mod,
        "trellismx_p8_attachment",
        lambda obj: SimpleNamespace(require_live=lambda: att) if obj is experts_obj else None,
    )

    res = inspect_bvt_decode_ffn(
        router=router,
        experts=experts_obj,
        shared=shared,
        correction=correction,
        tokens=6,
        hidden_size=6144,
        top_k=8,
        score_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=2.5,
        world_size=1,
        rank=0,
        mode="decode",
        runtime=None,
        device=cuda0,
        has_valid_tokens=True,
    )
    assert res is not None
    spec, tensors, got_att = res
    assert spec.bvt_allow_dual2_w1 is False
    assert spec.bvt_allow_dual2_w2 is True
    assert spec.bvt_allow_dual2_hi_w2 is True
    assert spec.bvt_has_w2_lut is True

    ffn = PreparedBvtDecodeFfn(spec, tensors, runtime=None, p8_attachment=got_att)
    kw = ffn._compile_kwargs(
        BvtDecodeFfnPlanConfig(transport="bypass", use_pdl=True),
        device_slot_selection=False,
        slot_bias=0,
    )
    assert kw["ffn_only"] is True
    assert kw["use_mhc"] is False
    assert kw["epilogue_mode"] == EPILOGUE_POST_ONLY
    assert kw["w1_sign_xor_mode"] == "hash_msb_d2"
    assert kw["w2_sign_xor_mode"] == "pair_msb_swap"
    assert kw["allow_dual2_w2"] is True
    assert kw["allow_dual2_hi_w2"] is True
    assert kw["has_w2_lut"] is True
    assert kw["has_valid_tokens"] is True

    # Verify run_eager forwards resid_in == resid_out (in-place), w2_lut_u16, and records SM floor.
    captured: dict[str, object] = {}
    ffn._runners = {(False, 0): lambda **run_kw: captured.update(run_kw)}
    ffn.scratch = torch.zeros((4096,), dtype=torch.uint8)
    ffn.work_scratch_nbytes = 16384
    norm_t = torch.zeros((6, 6144), dtype=torch.bfloat16)
    resid_t = torch.zeros((6, 6144), dtype=torch.bfloat16)
    valid_t = torch.tensor([4], dtype=torch.int32)
    import b12x._lib.utils.device as dev_mod

    with monkeypatch.context() as mp:
        mp.setattr(pd_mod.torch.cuda, "current_stream", lambda _dev=None: SimpleNamespace(cuda_stream=0))
        mp.setattr(pd_mod.torch.cuda, "is_available", lambda: True)
        mp.setattr(dev_mod, "get_active_sm_count", lambda _dev=None, stream=None, available_sms=None: 188)
        with track_capture_min_compute_sms() as sm_tracker:
            ffn.run_eager(
                normalized=norm_t,
                residual=resid_t,
                num_valid_tokens=valid_t,
                scratch=ffn.scratch,
                work_scratch=torch.zeros((16384,), dtype=torch.uint8),
            )
    assert captured["resid_in"] is resid_t
    assert captured["resid_out"] is resid_t
    assert captured["w2_lut_u16"] is tensors["w2_lut_u16"]
    assert captured["routed_scaling_factor"] == 2.5
    assert captured["num_valid_tokens"] is valid_t
    assert sm_tracker["min_compute_sms"] == 188

    # Verify Ignition AOT FakeTensorMode tracing and forward_metadata / pickle round-trip.
    ffn.device = torch.device("cpu")
    with FakeTensorMode(allow_non_fake_inputs=True):
        fake_norm = torch.empty((6, 6144), dtype=torch.bfloat16)
        fake_res = torch.empty((6, 6144), dtype=torch.bfloat16)
        fake_valid = torch.empty((1,), dtype=torch.int32)
        out = ffn(fake_norm, fake_res, num_valid_tokens=fake_valid)
        assert out is fake_res

    from ignition.preparation.aot import BoundForward

    def _mutate_runner(**run_kw):
        run_kw["resid_out"].add_(2.0)

    ffn._runners = {(False, 0): _mutate_runner}

    def _fn(x, r, v):
        return ffn(x, r, num_valid_tokens=v)

    art = aot_forward(_fn, example_args=(norm_t, resid_t, valid_t))
    bound = BoundForward(art, _fn, cache_hit=False, takes_args=True)
    bound.prepare_capture()
    aot_out = bound.run_for(_fn, (norm_t, resid_t, valid_t))
    assert torch.equal(aot_out, torch.full_like(resid_t, 2.0))
    assert torch.equal(resid_t, torch.full_like(resid_t, 2.0))

    # Ignition forward_metadata round-trip (used by staged_compile workers) and pickle check.
    for attr, val in list(vars(ffn).items()):
        if isinstance(val, _FakeCudaTensor):
            raw_t = val.as_subclass(torch.Tensor)
            setattr(
                ffn,
                attr,
                raw_t.view(torch.uint8).clone()
                if raw_t.dtype in (torch.float8_e4m3fn, torch.uint16)
                else raw_t.clone(),
            )
    roundtrip = pickle.loads(pickle.dumps(ffn))
    assert roundtrip.handle == ffn.handle
    assert roundtrip.runtime is None
    assert roundtrip._runners == {}
    assert pd_mod._BVT_DECODE_FFN_OWNERS.get(ffn.handle) is ffn

    raw_meta = fm_dumps(ffn)
    with bind_device(torch.device("cpu")):
        meta_roundtrip = fm_loads(raw_meta)
    assert isinstance(meta_roundtrip, PreparedBvtDecodeFfn)
    assert meta_roundtrip.handle == ffn.handle
    assert meta_roundtrip.runtime is None
    assert meta_roundtrip._runners == {}


def test_glm54_moe_prefill_skip_zero_scatter_and_fallback(monkeypatch):
    """Verify GLM-5.4 prefill passes skip_zero_scatter=True for resident P8 experts and executes shared first."""
    recorded_init_kwargs: list[dict[str, object]] = []
    call_order: list[str] = []

    class _DummyRouterProj:
        def __init__(self, source, weight, out, **_kw):
            self.plan = SimpleNamespace()

        def functional(self, **_kw):
            return self

        def __call__(self, x):
            call_order.append("router_proj")
            return torch.zeros((x.shape[0], 256), dtype=torch.float32)

    class _DummyRouter:
        def __init__(self, logits, scratch, **_kw):
            self.plan = SimpleNamespace()

        def functional(self, **_kw):
            return self

        def __call__(self, logits, num_valid_tokens=None):
            del logits, num_valid_tokens
            call_order.append("routing")
            return SimpleNamespace(
                ids=torch.zeros((4, 8), dtype=torch.int32),
                weights=torch.ones((4, 8), dtype=torch.float32),
            )

    class _DummyMLP:
        supports_residual = False

        def __init__(self, *_a, **_kw):
            self.plan = SimpleNamespace()

        def functional(self, **_kw):
            return self

        def __call__(self, x, residual=None):
            del residual
            call_order.append("shared")
            return x + 1.0

    class _DummyExperts:
        def __init__(self, *_a, skip_zero_scatter=False, **_kw):
            recorded_init_kwargs.append({"skip_zero_scatter": skip_zero_scatter})
            self.supports_preinit_scatter = bool(skip_zero_scatter)
            self.plan = SimpleNamespace()

        def functional(self, **_kw):
            return self

        def __call__(self, x, ids, weights, *, num_valid_tokens=None, output=None, skip_zero_scatter=False):
            del x, ids, weights, num_valid_tokens
            call_order.append(f"experts(skip={skip_zero_scatter},has_out={output is not None})")
            return output if output is not None else torch.zeros((4, 6144), dtype=torch.bfloat16)

    monkeypatch.setattr(glm54_moe_mod, "UnquantizedProjection", _DummyRouterProj)
    monkeypatch.setattr(glm54_moe_mod, "PreparedRouter", _DummyRouter)
    monkeypatch.setattr(glm54_moe_mod, "PreparedMLP", _DummyMLP)
    monkeypatch.setattr(glm54_moe_mod, "PreparedRoutedExperts", _DummyExperts)
    monkeypatch.setattr(glm54_moe_mod, "_shared_activation_mode", lambda _w: "auto")
    monkeypatch.setattr(glm54_moe_mod, "_is_trellismx_p8_experts", lambda obj: bool(getattr(obj, "is_p8", False)))
    monkeypatch.setattr(glm54_moe_mod, "_b12x_p8_supports_skip_zero_scatter", lambda: True)

    gate = SimpleNamespace(
        num_experts=256,
        top_k=8,
        routed_scaling_factor=2.5,
        num_group=1,
        topk_group=1,
        norm_topk_prob=True,
    )
    module = SimpleNamespace(gate=gate)
    source = torch.zeros((4, 6144), dtype=torch.bfloat16)
    scratch = glm54_moe_mod.MoeScratch.allocate(4, 4, torch.device("cpu"))
    p8_experts = SimpleNamespace(num_experts=256, hidden_size=6144, intermediate_size=512, is_p8=True)
    weights = SimpleNamespace(
        router=torch.zeros((256, 6144), dtype=torch.bfloat16),
        correction=torch.zeros((256,), dtype=torch.float32),
        shared=SimpleNamespace(gate_up=None, down=None),
        experts=p8_experts,
        experts_a4_prefill=False,
    )

    moe_prefill = glm54_moe_mod.PreparedGlm54Moe(
        module, source, weights, scratch, session=None, name="l3", workspace=None, prefill=True
    ).functional(session=None)
    assert recorded_init_kwargs[-1]["skip_zero_scatter"] is True

    out = moe_prefill(source, combine_output=True)
    assert call_order == ["router_proj", "routing", "shared", "experts(skip=True,has_out=True)"]
    assert torch.allclose(out, source + 1.0)

    # _run_schedule also takes the preinit scatter path for serial combine_output=True.
    call_order.clear()
    out_sched = moe_prefill._run_schedule(source, schedule="serial", combine_output=True)
    assert call_order == ["router_proj", "routing", "shared", "experts(skip=True,has_out=True)"]
    assert torch.allclose(out_sched, source + 1.0)

    # combine_output=False returns (routed, shared) without preinit scatter.
    call_order.clear()
    routed, shared_out = moe_prefill(source, combine_output=False)
    assert call_order == ["router_proj", "routing", "experts(skip=False,has_out=False)", "shared"]
    assert routed.shape == (4, 6144) and shared_out.shape == (4, 6144)

    # Decode mode (prefill=False) does not request skip_zero_scatter.
    glm54_moe_mod.PreparedGlm54Moe(
        module, source, weights, scratch, session=None, name="l3_dec", workspace=None, prefill=False
    )
    assert recorded_init_kwargs[-1]["skip_zero_scatter"] is False


def test_glm54_decoder_layer_bvt_ffn_wiring_and_cycle1_sharing(monkeypatch):
    """Verify PreparedGlm54DecoderLayer wires PreparedBvtDecodeFfn in decode and shares it across cycle 1."""
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.glm54 import decoder as glm54_dec_mod
    from hyperflare_recipes.recipes.glm54.weights import LayerWeights, MoEWeights

    declare_calls: list[str] = []
    functional_calls: list[str] = []
    ffn_calls: list[tuple[torch.Tensor, torch.Tensor, object]] = []

    class _FakeAttn:
        def __init__(self, *_a, **_kw):
            pass

        def prepare_cycle1(self, **_kw):
            return _FakeAttn()

        def functional(self, **_kw):
            functional_calls.append("attn")
            return self

        def __call__(self, norm_in, metadata, **_kw):
            del metadata
            return norm_in, torch.zeros((4, 8), dtype=torch.int32), torch.ones((4,), dtype=torch.int32)

    class _FakeReduce:
        single = True

        def __init__(self, *_a, **_kw):
            pass

        def functional(self, **_kw):
            functional_calls.append("attn_reduce")
            return self

        def __call__(self, x):
            return x

    class _FakePersistentFfn:
        def __init__(self, spec, tensors, *, runtime, p8_attachment=None):
            self.spec = spec
            self.tensors = tensors
            self.runtime = runtime
            self.p8_attachment = p8_attachment

        def declare_plans(self, session, *, workspace, name, local_scratch_pool=None):
            del session, workspace, local_scratch_pool
            declare_calls.append(name)

        def functional(self, *, session=None):
            del session
            functional_calls.append("persistent_ffn")
            return self

        def __call__(self, norm_mlp, residual, *, num_valid_tokens=None):
            ffn_calls.append((norm_mlp, residual, num_valid_tokens))
            residual.add_(1.0)
            return residual

    monkeypatch.setattr(glm54_dec_mod, "PreparedGlm54MLA", _FakeAttn)
    monkeypatch.setattr(glm54_dec_mod, "PreparedAllReduce", _FakeReduce)
    monkeypatch.setattr(glm54_dec_mod.PreparedAllReduceRMSNorm, "fits", staticmethod(lambda *_a, **_kw: False))
    monkeypatch.setattr(glm54_dec_mod, "PreparedBvtDecodeFfn", _FakePersistentFfn)
    monkeypatch.setattr(
        glm54_dec_mod,
        "inspect_bvt_decode_ffn",
        lambda *_a, **_kw: (SimpleNamespace(tag="spec"), {"w": None}, SimpleNamespace(tag="att")),
    )
    monkeypatch.setattr(
        glm54_dec_mod,
        "rms_norm",
        lambda x, w, out, eps, round_before_weight=True: out.copy_(x),
    )

    gate = SimpleNamespace(weight=None, e_score_correction_bias=None)
    module = SimpleNamespace(
        self_attn=SimpleNamespace(),
        mlp=SimpleNamespace(gate=gate),
        input_layernorm=SimpleNamespace(weight=None, variance_epsilon=1e-5),
        post_attention_layernorm=SimpleNamespace(weight=None, variance_epsilon=1e-5),
    )
    moe_w = MoEWeights(
        router=torch.zeros((256, 6144), dtype=torch.bfloat16),
        correction=torch.zeros((256,), dtype=torch.float32),
        experts=SimpleNamespace(),
        shared=SimpleNamespace(),
    )
    layer_w = LayerWeights(
        attention={},
        mlp=moe_w,
        input_layernorm=torch.ones((6144,), dtype=torch.bfloat16),
        post_attention_layernorm=torch.ones((6144,), dtype=torch.bfloat16),
    )
    scratch = SimpleNamespace(
        residual=torch.zeros((4, 6144), dtype=torch.bfloat16),
        normalized=torch.zeros((4, 6144), dtype=torch.bfloat16),
        attention=SimpleNamespace(output=torch.zeros((4, 6144), dtype=torch.bfloat16)),
        attention_output=torch.zeros((4, 6144), dtype=torch.bfloat16),
        mlp=glm54_moe_mod.MoeScratch.allocate(4, 4, torch.device("cpu")),
        mlp_output=torch.zeros((4, 6144), dtype=torch.bfloat16),
    )
    source = torch.zeros((4, 6144), dtype=torch.bfloat16)
    valid = torch.tensor([3], dtype=torch.int32)

    layer = glm54_dec_mod.PreparedGlm54DecoderLayer(
        module,
        layer_w,
        source,
        scratch,
        state=SimpleNamespace(),
        metadata=SimpleNamespace(),
        mode="decode",
        runtime=None,
        coordinator=None,
        session=None,
        name="dec4.layer26",
        workspace=None,
        num_valid_tokens=valid,
        shard=TensorParallelShard(0, 4),
    )
    assert layer.persistent_ffn is not None
    assert layer.mlp is None
    assert layer.mlp_reduce is None
    assert declare_calls == ["dec4.layer26.bvt_decode_ffn"]

    # Looped cycle 1 view must reuse the exact same PreparedBvtDecodeFfn with zero duplicate plans.
    cycle1 = layer.prepare_cycle1(session=None, name="dec4.layer26.cycle1", workspace=None)
    assert cycle1.persistent_ffn is layer.persistent_ffn
    assert declare_calls == ["dec4.layer26.bvt_decode_ffn"]

    # Functionalizing both views functionalizes shared persistent_ffn exactly once.
    layer.functional(session=None)
    cycle1.functional(session=None)
    assert functional_calls.count("persistent_ffn") == 1

    # Executing both cycle 0 and cycle 1 invokes the shared persistent_ffn cleanly.
    h0 = torch.zeros((4, 6144), dtype=torch.bfloat16)
    out0, _, _ = layer(h0, SimpleNamespace(), num_valid_tokens=valid)
    out1, _, _ = cycle1(out0, SimpleNamespace(), num_valid_tokens=valid)
    assert len(ffn_calls) == 2
    assert ffn_calls[0][2] is valid and ffn_calls[1][2] is valid
    assert torch.all(out1 == 3.0)

