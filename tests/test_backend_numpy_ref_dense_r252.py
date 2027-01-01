# -*- coding: utf-8 -*-
"""R252: numpy_ref 参考后端补齐到 dense 可训练（core 54/54 + fallback 8/8）+ 后端注册/探测骨架。

守护点：
  1. `report()`: core 54/54、fallback 8/8、optional 仍 0/17、`trainable_dense is True`；
  2. `backend.available()` 含 numpy_ref；`get("numpy_ref")` 可用；`probe()` 不抛异常、
     不改变活动后端；工厂抛错时收进 error；
  3. 能力诚实：core 要求 `ensure_attn_nop` 可调用，但 numpy_ref 的 `CAPABILITIES`
     把 `native_attention` 显式收紧为 False（无设备内核不冒充）；
  4. 补齐的每个算子与独立 numpy 真值 / 数值梯度 / 有限差分对拍（前向 + 反向）；
  5. 不静默跨后端：`TG_BACKEND=numpy_ref` 时 `ops_provider.resolve("native.unary") is None`。

全部为 CPU 单测，不触碰真机/驱动；设备相关路径一律 [NEEDS_HARDWARE_CHECK]。
"""
import numpy as np
import pytest

from tgai_go.train import backend, ops_provider
from tgai_go.train.backends import numpy_ref
from tgai_go.train.backends.numpy_ref import NpBuf

F32 = np.float32


def _make():
    return numpy_ref.make()


@pytest.fixture(autouse=True)
def _reset_backend_state():
    backend.reset()
    yield
    backend.reset()


# ─────────────── 1. report / 注册 / 探测 ───────────────

def test_report_core_full_dense_trainable():
    r = backend.report(_make())
    assert r["core"] == (54, 54)
    assert r["fallback"] == (8, 8)
    assert r["optional"] == (0, 17)          # MoE 组不在本 PR 范围
    assert r["missing_core"] == []
    assert r["missing_fallback"] == []
    assert r["trainable_dense"] is True


def test_builtin_registry_contains_numpy_ref_and_get_works():
    assert "numpy_ref" in backend.available()
    inst = backend.get("numpy_ref")
    assert inst.name == "numpy_ref"
    assert backend.active_name() == "numpy_ref"
    rep = backend.report(inst)
    assert rep["missing_core"] == []


def test_probe_reports_without_touching_active_backend():
    assert backend.active_name() is None
    out = backend.probe(["numpy_ref", "not_a_registered_backend"])
    assert [o["name"] for o in out] == ["numpy_ref", "not_a_registered_backend"]
    assert out[0]["ok"] is True and out[0]["trainable_dense"] is True and out[0]["error"] is None
    assert out[1]["ok"] is False and out[1]["missing_core"] == [] and out[1]["error"]
    assert backend.active_name() is None       # 探测不改活动后端


def test_probe_captures_factory_failure(monkeypatch):
    def _boom():
        raise RuntimeError("boom-测试用不可用后端")

    monkeypatch.setitem(backend.BUILTIN_BACKENDS, "broken_t252", _boom)
    out = backend.probe(["broken_t252"])
    assert out[0]["ok"] is False and out[0]["trainable_dense"] is False
    assert "boom-测试用不可用后端" in out[0]["error"]
    assert backend.active_name() is None


def test_capabilities_stay_false_even_with_ensure_attn_nop_present():
    inst = _make()
    assert callable(inst.ensure_attn_nop)      # core 54 需要它可调用
    caps = backend.capabilities(inst)
    assert caps == {"fp16_gemm": False, "native_kernels": False,
                    "native_attention": False, "moe_ops": False}


def test_numpy_ref_active_backend_does_not_resolve_cuda_providers(monkeypatch):
    monkeypatch.setenv("TG_BACKEND", "numpy_ref")
    assert backend.selected_name() == "numpy_ref"
    assert ops_provider.resolve("native.unary") is None
    with pytest.raises(ops_provider.ProviderError):
        ops_provider.resolve("native.unary", strict=True)


# ─────────────── 2. 归一化：RMSNorm 前向 + 反向（有限差分） ───────────────

def test_rmsnorm_fwd_bwd():
    rng = np.random.default_rng(0)
    seq, d, eps = 4, 8, 1e-5
    x = rng.standard_normal((seq, d)).astype(F32)
    w = rng.standard_normal(d).astype(F32)
    inst = _make()
    y = inst.rmsnorm_fwd(NpBuf(x), NpBuf(w), seq, d, eps).arr
    rstd = 1.0 / np.sqrt((x.astype(np.float64) ** 2).mean(-1, keepdims=True) + eps)
    y_ref = (x.astype(np.float64) * rstd * w).astype(F32)
    np.testing.assert_allclose(y, y_ref, rtol=1e-5, atol=1e-6)

    dy = rng.standard_normal((seq, d)).astype(F32)
    dx, dw = inst.rmsnorm_bwd(NpBuf(dy), NpBuf(x), NpBuf(w), seq, d, eps)
    dx, dw = dx.arr, dw.arr

    def loss(xx, ww):
        r = 1.0 / np.sqrt((xx * xx).mean(-1, keepdims=True) + eps)
        return float((xx * r * ww * dy.astype(np.float64)).sum())

    h = 1e-6
    x64, w64 = x.astype(np.float64), w.astype(np.float64)
    gx = np.zeros_like(x64)
    for idx in np.ndindex(seq, d):
        xp, xm = x64.copy(), x64.copy()
        xp[idx] += h
        xm[idx] -= h
        gx[idx] = (loss(xp, w64) - loss(xm, w64)) / (2 * h)
    gw = np.zeros(d, np.float64)
    for j in range(d):
        wp, wm = w64.copy(), w64.copy()
        wp[j] += h
        wm[j] -= h
        gw[j] = (loss(x64, wp) - loss(x64, wm)) / (2 * h)
    np.testing.assert_allclose(dx, gx, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(dw, gw, rtol=1e-3, atol=1e-3)


# ─────────────── 3. softmax / log_softmax 前向与反向 ───────────────

def test_softmax_and_log_softmax_bwd():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((3, 7)).astype(F32)
    g = rng.standard_normal((3, 7)).astype(F32)
    inst = _make()
    y = inst.softmax_lastdim(NpBuf(x)).arr
    dx = inst.softmax_lastdim_bwd(NpBuf(g), NpBuf(y)).arr
    exp_dx = y.astype(np.float64) * (g.astype(np.float64)
                                     - (g.astype(np.float64) * y.astype(np.float64)).sum(-1, keepdims=True))
    np.testing.assert_allclose(dx, exp_dx.astype(F32), rtol=1e-5, atol=1e-6)

    ly = inst.log_softmax_lastdim(NpBuf(x)).arr
    x64 = x.astype(np.float64)
    m = x64.max(-1, keepdims=True)
    ref_ly = x64 - (m + np.log(np.exp(x64 - m).sum(-1, keepdims=True)))
    np.testing.assert_allclose(ly, ref_ly.astype(F32), rtol=1e-5, atol=1e-6)
    dly = inst.log_softmax_lastdim_bwd(NpBuf(g), NpBuf(ly)).arr
    ref_dly = g.astype(np.float64) - np.exp(ref_ly) * g.astype(np.float64).sum(-1, keepdims=True)
    np.testing.assert_allclose(dly, ref_dly.astype(F32), rtol=1e-5, atol=1e-5)


# ─────────────── 4. attention（nop 前向统计 + flash 反向，数值梯度对拍） ───────────────

def _attn_ref(q, k, v, scale):
    """独立三行参考（float64，因果 j<=i，返回 S, m, l, o）。"""
    seq = q.shape[0]
    S = np.einsum("shd,thd->sht", q, k) * scale
    mask = np.tril(np.ones((seq, seq), dtype=bool))
    S = np.where(mask[:, None, :], S, -np.inf)       # S: (seq, nh, seq)
    m = S.max(-1)
    E = np.where(mask[:, None, :], np.exp(S - m[..., None]), 0.0)
    l = E.sum(-1)
    o = np.einsum("sht,thd->shd", E / l[..., None], v)
    return S, m, l, o


def test_attn_nop_fwd_stats_and_bwd_flash():
    rng = np.random.default_rng(2)
    seq, nh, dh, scale = 6, 2, 4, 0.5
    q, k, v = (rng.standard_normal((seq, nh, dh)).astype(F32) for _ in range(3))
    inst = _make()
    o, m, l = inst.attn_nop_fwd_stats(NpBuf(q), NpBuf(k), NpBuf(v), scale)
    _, m_ref, l_ref, o_ref = _attn_ref(q.astype(np.float64), k.astype(np.float64),
                                       v.astype(np.float64), scale)
    np.testing.assert_allclose(o.arr, o_ref.astype(F32), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(m.arr, m_ref.astype(F32), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(l.arr, l_ref.astype(F32), rtol=1e-5, atol=1e-6)

    do = rng.standard_normal((seq, nh, dh)).astype(F32)
    dq, dk, dv = inst.attn_nop_bwd_flash(NpBuf(do), NpBuf(q), NpBuf(k), NpBuf(v), o, m, l, scale)

    q64, k64, v64, do64 = (a.astype(np.float64) for a in (q, k, v, do))

    def f(qq, kk, vv):
        return float((_attn_ref(qq, kk, vv, scale)[3] * do64).sum())

    h = 1e-6
    for pos, base, got in ((0, q, dq.arr), (1, k, dk.arr), (2, v, dv.arr)):
        num = np.zeros(base.shape, np.float64)
        for idx in np.ndindex(*base.shape):
            args_p = [q64.copy(), k64.copy(), v64.copy()]
            args_m = [q64.copy(), k64.copy(), v64.copy()]
            args_p[pos][idx] += h
            args_m[pos][idx] -= h
            num[idx] = (f(*args_p) - f(*args_m)) / (2 * h)
        np.testing.assert_allclose(got, num, rtol=2e-3, atol=2e-3)


# ─────────────── 5. 交叉熵 / embedding ───────────────

def test_ce_fwd_bwd():
    rng = np.random.default_rng(3)
    n, v = 4, 7
    logits = rng.standard_normal((n, v)).astype(F32)
    targets = np.array([0, 3, 6, 2], dtype=np.int32)
    inst = _make()
    loss = inst.ce_fwd(NpBuf(logits), NpBuf(targets, np.int32), n, v)
    assert loss.shape == ()
    L = logits.astype(np.float64)
    m = L.max(-1, keepdims=True)
    ref = (m[:, 0] + np.log(np.exp(L - m).sum(-1)) - L[np.arange(n), targets]).mean()
    assert abs(float(loss.arr) - ref) < 1e-5

    dl = inst.ce_bwd(NpBuf(logits), NpBuf(targets, np.int32), n, v).arr
    P = np.exp(L - m)
    P = P / P.sum(-1, keepdims=True)
    P[np.arange(n), targets] -= 1.0
    np.testing.assert_allclose(dl, (P / n).astype(F32), rtol=1e-5, atol=1e-6)


def test_emb_fwd_and_bwd():
    rng = np.random.default_rng(4)
    table = rng.standard_normal((5, 3)).astype(F32)
    ids = np.array([0, 4, 2, 4], dtype=np.int32)
    inst = _make()
    out = inst.emb_fwd(NpBuf(table), NpBuf(ids, np.int32), 4, 3, 5, (2, 2, 3)).arr
    np.testing.assert_allclose(out.reshape(4, 3), table[ids], rtol=1e-6, atol=1e-7)
    g = rng.standard_normal((4, 3)).astype(F32)
    dw = inst.emb_bwd(NpBuf(g), NpBuf(ids, np.int32), 4, 3, table.shape).arr
    ref = np.zeros_like(table)
    np.add.at(ref, ids, g)
    np.testing.assert_allclose(dw, ref, rtol=1e-6, atol=1e-6)


# ─────────────── 6. 索引计划：gather / scatter_add（切片 + repeat_interleave） ───────────────

def test_index_gather_and_scatter_add_slice_with_negative_stride():
    rng = np.random.default_rng(5)
    base = rng.standard_normal((4, 6)).astype(F32)
    inst = _make()
    # out[i,j] = base[2i, 5-2j]（负步长切片）
    got = inst.index_gather(NpBuf(base), (2, 3), 5, (1, 1), (12, -2)).arr
    np.testing.assert_allclose(got, base[0::2, 5::-2], rtol=1e-6, atol=1e-7)
    g = rng.standard_normal((2, 3)).astype(F32)
    back = inst.index_scatter_add(NpBuf(g), base.shape, 5, (1, 1), (12, -2)).arr
    roundtrip = inst.index_gather(NpBuf(back), (2, 3), 5, (1, 1), (12, -2)).arr
    np.testing.assert_allclose(roundtrip, g, rtol=1e-6, atol=1e-7)


def test_index_repeat_interleave_scatter_add_sums_duplicates():
    rng = np.random.default_rng(6)
    base = rng.standard_normal((2, 3)).astype(F32)
    inst = _make()
    # out[i,j] = base[i, j//2]
    got = inst.index_gather(NpBuf(base), (2, 6), 0, (1, 2), (3, 1)).arr
    np.testing.assert_allclose(got, np.repeat(base, 2, axis=1), rtol=1e-6, atol=1e-7)
    g = rng.standard_normal((2, 6)).astype(F32)
    back = inst.index_scatter_add(NpBuf(g), base.shape, 0, (1, 2), (3, 1)).arr
    np.testing.assert_allclose(back, g.reshape(2, 3, 2).sum(-1), rtol=1e-6, atol=1e-6)


# ─────────────── 7. 优化器：adamw / muon_momentum ───────────────

def test_adamw_update_formula():
    rng = np.random.default_rng(7)
    n = 6
    p0 = rng.standard_normal(n).astype(F32)
    g0 = rng.standard_normal(n).astype(F32)
    m0 = rng.standard_normal(n).astype(F32) * 0.1
    v0 = rng.random(n).astype(F32) * 0.01
    b1, b2, lr, wd, eps, bc1, bc2 = 0.9, 0.999, 1e-3, 0.01, 1e-8, 0.1, 0.01
    inst = _make()
    p, m, v = NpBuf(p0.copy()), NpBuf(m0.copy()), NpBuf(v0.copy())
    inst.adamw(p, NpBuf(g0), m, v, b1, 1 - b1, b2, 1 - b2, lr, lr * wd, eps, bc1, bc2, 1)
    pf, gf, mf, vf = (a.astype(np.float64) for a in (p0, g0, m0, v0))
    pi = pf - lr * wd * pf
    mi = b1 * mf + (1 - b1) * gf
    vi = b2 * vf + (1 - b2) * gf * gf
    exp_p = pi - lr * (mi / bc1) / (np.sqrt(vi / bc2) + eps)
    np.testing.assert_allclose(p.arr, exp_p.astype(F32), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(m.arr, mi.astype(F32), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(v.arr, vi.astype(F32), rtol=1e-5, atol=1e-6)


def test_muon_momentum_formula():
    rng = np.random.default_rng(8)
    n = 5
    p0, g0, b0 = (rng.standard_normal(n).astype(F32) for _ in range(3))
    inst = _make()
    p, g, buf, u = NpBuf(p0.copy()), NpBuf(g0), NpBuf(b0.copy()), NpBuf(np.zeros(n, F32))
    inst.muon_momentum(p, g, buf, u, 0.95, 0.1, 1, 1)
    pf, gf, bf = (a.astype(np.float64) for a in (p0, g0, b0))
    exp_p = pf - 0.1 * pf
    exp_b = 0.95 * bf + gf
    exp_u = gf + 0.95 * exp_b
    np.testing.assert_allclose(p.arr, exp_p.astype(F32), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(buf.arr, exp_b.astype(F32), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(u.arr, exp_u.astype(F32), rtol=1e-5, atol=1e-6)


# ─────────────── 8. 融合核（fallback）：SiLU / RoPE / attn_mask_softmax ───────────────

def test_silu_mul_fwd_bwd_matches_formula_and_finite_difference():
    rng = np.random.default_rng(9)
    x = np.array([-1.5, -0.2, 0.0, 0.7, 2.0, 5.0], dtype=F32)
    b = np.array([1.0, 2.0, -1.0, 0.5, 1.5, -2.0], dtype=F32)
    inst = _make()
    a = NpBuf(x.copy())
    y = inst.silu_mul_fwd(a, NpBuf(b))
    assert y is a                                   # 原地，返回同一缓冲
    x64, b64 = x.astype(np.float64), b.astype(np.float64)
    silu = lambda v: v / (1.0 + np.exp(-v))
    np.testing.assert_allclose(a.arr, (silu(x64) * b64).astype(F32), rtol=1e-6, atol=1e-7)

    a2 = NpBuf(x.copy())
    assert inst.silu_fwd_inplace(a2) is a2
    np.testing.assert_allclose(a2.arr, silu(x64).astype(F32), rtol=1e-6, atol=1e-7)

    g = rng.standard_normal(x.size).astype(F32)
    da, db = inst.silu_mul_bwd(NpBuf(g), NpBuf(x), NpBuf(b))
    da_1 = inst.silu_bwd_da(NpBuf(g), NpBuf(x)).arr
    g64 = g.astype(np.float64)
    h = 1e-6
    num_da = np.zeros(x.size, np.float64)
    num_db = np.zeros(x.size, np.float64)
    for i in range(x.size):
        xp, xm = x64.copy(), x64.copy()
        xp[i] += h
        xm[i] -= h
        num_da[i] = (float((silu(xp) * b64 * g64).sum()) - float((silu(xm) * b64 * g64).sum())) / (2 * h)
        bp, bm = b64.copy(), b64.copy()
        bp[i] += h
        bm[i] -= h
        num_db[i] = (float((silu(x64) * bp * g64).sum()) - float((silu(x64) * bm * g64).sum())) / (2 * h)
    np.testing.assert_allclose(da.arr, num_da, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(db.arr, num_db, rtol=1e-3, atol=1e-3)
    # b=1 时 silu_bwd_da 与 da 一致（同一 g、同一 a）
    np.testing.assert_allclose(da_1, inst.silu_mul_bwd(NpBuf(g), NpBuf(x), NpBuf(np.ones_like(b)))[0].arr,
                               rtol=1e-6, atol=1e-7)


def test_fused_rope_forward_inplace_and_adjoint():
    rng = np.random.default_rng(10)
    n = 12
    x0 = rng.standard_normal(n).astype(F32)
    cos = rng.uniform(-1.0, 1.0, n).astype(F32)
    sin = rng.uniform(-1.0, 1.0, n).astype(F32)
    inst = _make()
    xb = NpBuf(x0.copy())
    ret = inst.fused_rope_(xb, NpBuf(cos), NpBuf(sin))
    assert ret is xb                                # 原地
    ref = x0.astype(np.float64).copy()
    for k in range(0, n, 2):
        a0, a1 = x0[k].astype(np.float64), x0[k + 1].astype(np.float64)
        ref[k] = a0 * cos[k].astype(np.float64) - a1 * sin[k].astype(np.float64)
        ref[k + 1] = a0 * sin[k + 1].astype(np.float64) + a1 * cos[k + 1].astype(np.float64)
    np.testing.assert_allclose(xb.arr, ref.astype(F32), rtol=1e-6, atol=1e-7)

    # 反向 = 前向转置：<R(x), g> == <x, R^T(g)>
    g = rng.standard_normal(n).astype(F32)
    dx = inst.fused_rope_bwd(NpBuf(g), NpBuf(cos), NpBuf(sin)).arr
    lhs = float((xb.arr.astype(np.float64) * g.astype(np.float64)).sum())
    rhs = float((x0.astype(np.float64) * dx.astype(np.float64)).sum())
    assert abs(lhs - rhs) <= 1e-4 * max(abs(lhs), 1.0)


def test_attn_mask_softmax_inplace_and_bwd():
    rng = np.random.default_rng(11)
    rows, k = 4, 6
    s = rng.standard_normal((rows, k)).astype(F32)
    inst = _make()
    sb = NpBuf(s.copy())
    out, lse = inst.attn_mask_softmax_(sb, causal=True, want_lse=True)
    assert out is sb and lse is not None
    ref = np.zeros((rows, k), np.float64)
    ref_lse = np.zeros(rows, np.float64)
    for r in range(rows):
        pos = r % k
        v = s[r, :pos + 1].astype(np.float64)
        m = v.max()
        e = np.exp(v - m)
        ref[r, :pos + 1] = e / e.sum()
        ref_lse[r] = m + np.log(e.sum())
    np.testing.assert_allclose(sb.arr, ref.astype(F32), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(lse.arr, ref_lse.astype(F32), rtol=1e-6, atol=1e-6)

    dp = rng.standard_normal((rows, k)).astype(F32)
    ds = inst.attn_mask_softmax_bwd(NpBuf(dp), NpBuf(sb.arr)).arr
    dp64 = dp.astype(np.float64)
    exp_ds = ref * (dp64 - (dp64 * ref).sum(-1, keepdims=True))
    np.testing.assert_allclose(ds, exp_ds.astype(F32), rtol=1e-6, atol=1e-7)

    # causal=False 时等于普通 softmax（且不返回 lse）
    s2 = rng.standard_normal((rows, k)).astype(F32)
    b2 = NpBuf(s2.copy())
    out2, lse2 = inst.attn_mask_softmax_(b2, causal=False)
    assert out2 is b2 and lse2 is None
    np.testing.assert_allclose(b2.arr, inst.softmax_lastdim(NpBuf(s2)).arr, rtol=1e-6, atol=1e-7)


# ─────────────── 9. 内部钩子：没有设备内核必须坦白 ───────────────

def test_internal_hooks_are_honest_about_missing_device_module():
    inst = _make()
    with pytest.raises(NotImplementedError) as ei:
        inst._fn("ewise_add")
    assert "NEEDS_HARDWARE_CHECK" in str(ei.value)
    assert inst._numpy_exact_gemm(16, 16, 8) is True
    assert inst._numpy_exact_gemm(65, 16, 8) is False
    assert inst._numpy_exact_gemm(16, 16, 17) is False
