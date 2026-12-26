# -*- coding: utf-8 -*-
"""R129 — 线性代数（`T.linalg.*`，numpy float64 内核；torch 语义对齐）.

提供：
  linalg.det / inv / solve / cholesky / qr / svd / eigvalsh / eigh / eigvals / lstsq / pinv /
  matrix_rank / norm / vector_norm / slogdet

说明（如实）：
  * 计算在 numpy float64 上做，结果转 float32 Tensor（或元组）；CPU host。
  * **可微性**：`det / inv / solve` 提供解析反向（对输入矩阵与 rhs）；`cholesky` 反向（下三角 L）；其余（qr/svd/eig*/pinv/
    lstsq/matrix_rank）**不可微**（返回 requires_grad=False；torch 的这类算子在多数情况下可用 autograd，本实现不声称对齐）。
  * 复数特征值以 (real, imag) 两个 float32 Tensor 返回（torch 是 complex dtype；ORV 无 complex）。
  * 大批 / 复数 / 奇异矩阵的行为按 numpy.linalg 的异常（LinAlgError → 转成 RuntimeError 带修法提示）。
"""
import numpy as np

from . import Tensor, _as_tensor, _acc

__all__ = ["_LinalgNamespace", "linalg"]


def _np(t):
    # R144: CUDA 输入 → 明确报错（此前 to_numpy 后静默返回 CPU 张量 = device drop）
    if getattr(t, "device", "cpu") == "cuda":
        raise NotImplementedError(
            "linalg: CUDA 输入尚未实现（host numpy 参考实现，以前会静默返回 CPU 张量）"
            + "。修法：先 .cpu() 再算；linalg.vector_norm / norm(dim=…) 支持 CUDA")
    return np.asarray(t.to_numpy() if hasattr(t, "to_numpy") else t, np.float64)


def _wrap_linalg_error(fn_name):
    """numpy LinAlgError → RuntimeError（带修法提示）。"""
    import numpy.linalg as _nl
    try:
        return None, _nl.LinAlgError
    except Exception:
        return None, Exception


def _t(a):
    return Tensor(np.ascontiguousarray(np.asarray(a, np.float32)))


def _tensor_or_out(a):
    return Tensor(np.ascontiguousarray(np.asarray(a, np.float32)))



# ---------------------------------------------------------------------------
# R149: CUDA 路径（host numpy 值 + CUDA Tensor；可微 4 个用 g.to_numpy() 转 GpuBuf 梯度）
# ---------------------------------------------------------------------------

def _cuda_of(A):
    """CUDA Tensor → CPU float32 Tensor（给 host numpy 路径当输入）。"""
    return Tensor(np.ascontiguousarray(np.asarray(A.to_numpy(), np.float32)))


def _det_cuda(a):
    from . import _cuda as _cuda_fn
    rt = _cuda_fn()
    an = np.asarray(a.to_numpy(), np.float64)
    if an.ndim != 2 or an.shape[0] != an.shape[1]:
        raise RuntimeError("linalg.det: 需要方阵，收到 %s" % (tuple(a.shape),))
    d = float(np.linalg.det(an))
    need = bool(a.requires_grad)
    out = Tensor._from_gpu(rt.h2d(np.asarray(d, np.float32)), requires_grad=need,
                           _parents=(a,) if need else ())
    if need:
        def bw(g, grads):
            gg = float(np.asarray(g.to_numpy()).reshape(-1)[0])
            inv = np.linalg.inv(an)
            _acc(grads, a, rt.h2d(np.ascontiguousarray((gg * d * inv.T).astype(np.float32))))
        out._backward = bw
    return out


def _inv_cuda(a):
    from . import _cuda as _cuda_fn
    rt = _cuda_fn()
    an = np.asarray(a.to_numpy(), np.float64)
    if an.ndim != 2 or an.shape[0] != an.shape[1]:
        raise RuntimeError("linalg.inv: 需要方阵，收到 %s" % (tuple(a.shape),))
    try:
        ai = np.linalg.inv(an)
    except Exception as e:
        raise RuntimeError("linalg.inv: 矩阵奇异不可逆（%s）" % (e,) + "。修法：检查秩或用 pinv")
    need = bool(a.requires_grad)
    out = Tensor._from_gpu(rt.h2d(np.ascontiguousarray(ai.astype(np.float32))), requires_grad=need,
                           _parents=(a,) if need else ())
    if need:
        def bw(g, grads):
            gg = np.asarray(g.to_numpy(), np.float64)
            dx = -(ai.T @ gg @ ai.T)
            _acc(grads, a, rt.h2d(np.ascontiguousarray(dx.astype(np.float32))))
        out._backward = bw
    return out


def _solve_cuda(a, b, left):
    from . import _cuda as _cuda_fn
    rt = _cuda_fn()
    an = np.asarray(a.to_numpy(), np.float64)
    bn = np.asarray(b.to_numpy(), np.float64)
    if an.ndim != 2 or an.shape[0] != an.shape[1]:
        raise RuntimeError("linalg.solve: A 需要方阵，收到 %s" % (tuple(a.shape),))
    if not left:
        if bn.ndim != 2 or bn.shape[1] != an.shape[0]:
            raise RuntimeError("linalg.solve(left=False): B 需要 2-D (k, n)，n=A.shape[0]=%d；收到 %s"
                               % (an.shape[0], tuple(bn.shape),))
        try:
            x = np.linalg.solve(an.T, bn.T).T
        except Exception as e:
            raise RuntimeError("linalg.solve: 矩阵奇异或形状不符（%s）" % (e,)
                               + "。修法：检查 A 是否可逆、B 形状是否匹配")
        need = bool(a.requires_grad or b.requires_grad)
        out = Tensor._from_gpu(rt.h2d(np.ascontiguousarray(x.astype(np.float32))), requires_grad=need,
                               _parents=(a, b) if need else ())
        if need:
            def bw(g, grads):
                gg = np.asarray(g.to_numpy(), np.float64)
                an_inv = np.linalg.inv(an)
                if a.requires_grad:
                    _acc(grads, a, rt.h2d(np.ascontiguousarray(-(x.T @ gg @ an_inv.T).astype(np.float32))))
                if b.requires_grad:
                    _acc(grads, b, rt.h2d(np.ascontiguousarray((gg @ an_inv.T).astype(np.float32))))
            out._backward = bw
        return out
    try:
        x = np.linalg.solve(an, bn)
    except Exception as e:
        raise RuntimeError("linalg.solve: 矩阵奇异或形状不符（%s）" % (e,)
                           + "。修法：检查 A 是否可逆、B 形状是否匹配")
    need = bool(a.requires_grad or b.requires_grad)
    out = Tensor._from_gpu(rt.h2d(np.ascontiguousarray(x.astype(np.float32))), requires_grad=need,
                           _parents=(a, b) if need else ())
    if need:
        def bw(g, grads):
            gg = np.asarray(g.to_numpy(), np.float64)
            an_inv_T = np.linalg.inv(an).T
            if a.requires_grad:
                if gg.ndim == 1:
                    gx = gg.reshape(-1, 1) @ x.reshape(1, -1)
                else:
                    gx = gg @ x.T
                _acc(grads, a, rt.h2d(np.ascontiguousarray(-(an_inv_T @ gx).astype(np.float32))))
            if b.requires_grad:
                _acc(grads, b, rt.h2d(np.ascontiguousarray((an_inv_T @ gg).astype(np.float32))))
        out._backward = bw
    return out


def _cholesky_cuda(a, upper):
    from . import _cuda as _cuda_fn
    rt = _cuda_fn()
    an = np.asarray(a.to_numpy(), np.float64)
    if an.ndim != 2 or an.shape[0] != an.shape[1]:
        raise RuntimeError("linalg.cholesky: 需要方阵，收到 %s" % (tuple(a.shape),) + "。修法：传 2-D 方阵")
    try:
        L = np.linalg.cholesky(an)
    except Exception as e:
        raise RuntimeError("linalg.cholesky: 矩阵不是正定（%s）" % (e,)
                           + "。修法：确认 A 对称正定，或先加小对角 jitter")
    need = bool(a.requires_grad)
    out = Tensor._from_gpu(rt.h2d(np.ascontiguousarray(L.astype(np.float32))), requires_grad=need,
                           _parents=(a,) if need else ())
    if need:
        def bw(g, grads):
            gg = np.asarray(g.to_numpy(), np.float64)
            Li = np.linalg.inv(L)
            M = np.tril(L.T @ gg) - 0.5 * np.diag(np.diag(L.T @ gg))
            c = Li.T @ M @ Li
            dx = 0.5 * (c + c.T)
            _acc(grads, a, rt.h2d(np.ascontiguousarray(dx.astype(np.float32))))
        out._backward = bw
    if upper:
        return Tensor._from_gpu(rt.h2d(np.ascontiguousarray(L.T.astype(np.float32))))  # 同 CPU: _t(L.T) 不可微
    return out


class _LinalgNamespace(object):
    """torch.linalg 风格命名空间（挂到 T.linalg）。"""

    # ---- 范数 ----
    @staticmethod
    def vector_norm(x, ord=2, dim=None, keepdim=False):
        from .vector_ops import vector_norm
        return vector_norm(x, ord, dim=dim, keepdim=keepdim)

    @staticmethod
    def norm(x, ord=None, dim=None, keepdim=False):
        """linalg.norm：2-D 且 dim=None 时矩阵范数（ord None/'fro'=Frobenius, 1=max 列和, -1, inf=max 行和, -inf,
        2/-2=最大/最小奇异值, 'nuc'=奇异值之和）；dim 给定 → vector norm（p 语义）。"""
        t = _as_tensor(x)
        shp = tuple(int(s) for s in t.shape)
        nd = len(shp)
        if dim is not None:
            p = ord
            if p is None:
                p = 2
            if isinstance(p, str) and p.lower() == "fro":
                p = 2
            if str(p).lower() in ("nuc",):
                raise RuntimeError("linalg.norm(ord='nuc') 只在 dim=None 时支持")
            return _LinalgNamespace.vector_norm(t, p, dim=dim, keepdim=keepdim)
        if nd > 2 or nd == 0:
            raise RuntimeError("linalg.norm(dim=None) 支持 1-D/2-D；收到 %d-D。修法：给 dim 或展平" % nd)
        if nd == 1:
            p = 2 if ord is None else ord
            if isinstance(p, str) and p.lower() == "fro":
                p = 2
            from .vector_ops import vector_norm
            return vector_norm(t, p)
        if getattr(t, "device", "cpu") == "cuda":
            return _LinalgNamespace.norm(
                Tensor(np.ascontiguousarray(np.asarray(t.to_numpy(), np.float32))),
                ord, dim=None, keepdim=keepdim).cuda()
        a = _np(t)
        if ord is None or (isinstance(ord, str) and ord.lower() == "fro"):
            return Tensor(np.asarray(np.sqrt((a * a).sum()), np.float32))
        if ord == "nuc":
            return Tensor(np.asarray(np.sum(np.linalg.svd(a, compute_uv=False)), np.float32))
        pf = float(ord)
        if pf == 1.0:
            return Tensor(np.asarray(np.abs(a).sum(axis=0).max(), np.float32))
        if pf == -1.0:
            return Tensor(np.asarray(np.abs(a).sum(axis=0).min(), np.float32))
        if pf == float("inf"):
            return Tensor(np.asarray(np.abs(a).sum(axis=1).max(), np.float32))
        if pf == float("-inf"):
            return Tensor(np.asarray(np.abs(a).sum(axis=1).min(), np.float32))
        sv = np.linalg.svd(a, compute_uv=False)
        if pf == 2.0:
            return Tensor(np.asarray(sv.max(), np.float32))
        if pf == -2.0:
            return Tensor(np.asarray(sv.min(), np.float32))
        raise ValueError("linalg.norm: 2-D 矩阵不支持 ord=%r（用 fro/1/-1/inf/-inf/2/-2/nuc）" % (ord,))

    # ---- 分解（不可微，值对齐） ----
    @staticmethod
    def cholesky(A, upper=False):
        """torch.linalg.cholesky(A, upper=False)：对称正定矩阵的 Cholesky 分解。返回 L（下三角）；upper=True → U=L^T。

        可微：对下三角 L 的输入反向（torch 语义：只用下三角）—— 简化：提供解析反向（只支持下三角）；
        实现在 `_chol_backward`。
        """
        a = _as_tensor(A)
        if getattr(a, "device", "cpu") == "cuda":
            return _cholesky_cuda(a, upper)
        an = _np(a)
        if an.ndim != 2 or an.shape[0] != an.shape[1]:
            raise RuntimeError("linalg.cholesky: 需要方阵，收到 %s" % (tuple(a.shape),) + "。修法：传 2-D 方阵")
        try:
            L = np.linalg.cholesky(an)
        except Exception as e:
            raise RuntimeError("linalg.cholesky: 矩阵不是正定（%s）" % (e,)
                               + "。修法：确认 A 对称正定，或先加小对角 jitter")
        out = Tensor(np.ascontiguousarray(L.astype(np.float32)), requires_grad=bool(a.requires_grad),
                     _parents=(a,) if a.requires_grad else ())
        if a.requires_grad:
            def bw(g, grads):
                gg = np.asarray(g, np.float64)
                # dA = sym( L^{-T} Φ(L^T g) L^{-1} ), Φ(M)=tril(M)-½diag(M)  (数值对拍 torch 3 组 + 3×3 ≤3e-17)
                Li = np.linalg.inv(L)
                M = np.tril(L.T @ gg) - 0.5 * np.diag(np.diag(L.T @ gg))
                c = Li.T @ M @ Li
                dx = 0.5 * (c + c.T)
                _acc(grads, a, dx.astype(np.float32))
            out._backward = bw
        if upper:
            return out.T if False else _t(L.T)
        return out

    @staticmethod
    def qr(A, mode="reduced"):
        """torch.linalg.qr(A, mode='reduced'|'complete'|'r')：返回 (Q, R) 或 R。不可微（值对齐 numpy）。"""
        if getattr(A, "device", "cpu") == "cuda":
            res = _LinalgNamespace.qr(_cuda_of(A), mode)
            if isinstance(res, tuple):
                return tuple(x.cuda() for x in res)
            return res.cuda()
        a = _np(A)
        if a.ndim != 2:
            raise RuntimeError("linalg.qr: 需要 2-D 矩阵，收到 %s" % (a.shape,) + "。修法：传 [M,N]")
        if mode not in ("reduced", "complete", "r"):
            raise ValueError("linalg.qr: mode 必须是 'reduced'/'complete'/'r'，收到 %r" % (mode,))
        q, r = np.linalg.qr(a, mode="complete" if mode == "complete" else "reduced")
        if mode == "r":
            return _t(r)
        return _t(q), _t(r)

    @staticmethod
    def svd(A, full_matrices=True):
        """torch.linalg.svd(A, full_matrices=True)：返回 (U, S, Vh)。不可微（值对齐 numpy）。"""
        if getattr(A, "device", "cpu") == "cuda":
            return tuple(x.cuda() for x in _LinalgNamespace.svd(_cuda_of(A), full_matrices))
        a = _np(A)
        if a.ndim != 2:
            raise RuntimeError("linalg.svd: 需要 2-D 矩阵，收到 %s" % (a.shape,))
        u, s, vh = np.linalg.svd(a, full_matrices=bool(full_matrices))
        return _t(u), _t(s), _t(vh)

    @staticmethod
    def eigvalsh(A, UPLO="L"):
        """torch.linalg.eigvalsh(A)：对称矩阵特征值（升序）。不可微。"""
        if getattr(A, "device", "cpu") == "cuda":
            return _LinalgNamespace.eigvalsh(_cuda_of(A), UPLO).cuda()
        a = _np(A)
        if a.ndim != 2 or a.shape[0] != a.shape[1]:
            raise RuntimeError("linalg.eigvalsh: 需要方阵，收到 %s" % (a.shape,))
        w = np.linalg.eigvalsh(a if str(UPLO).upper() == "L" else a)
        return _t(np.sort(w))

    @staticmethod
    def eigh(A, UPLO="L"):
        """torch.linalg.eigh(A)：返回 (eigenvalues, eigenvectors)（升序）。不可微。"""
        if getattr(A, "device", "cpu") == "cuda":
            return tuple(x.cuda() for x in _LinalgNamespace.eigh(_cuda_of(A), UPLO))
        a = _np(A)
        if a.ndim != 2 or a.shape[0] != a.shape[1]:
            raise RuntimeError("linalg.eigh: 需要方阵，收到 %s" % (a.shape,))
        w, v = np.linalg.eigh(a)
        return _t(w), _t(v)

    @staticmethod
    def eigvals(A):
        """torch.linalg.eigvals(A)：一般矩阵特征值（可能复数）→ 返回 (real, imag) 两个 Tensor。不可微。"""
        if getattr(A, "device", "cpu") == "cuda":
            return tuple(x.cuda() for x in _LinalgNamespace.eigvals(_cuda_of(A)))
        a = _np(A)
        if a.ndim != 2 or a.shape[0] != a.shape[1]:
            raise RuntimeError("linalg.eigvals: 需要方阵，收到 %s" % (a.shape,))
        w = np.linalg.eigvals(a)
        return _t(w.real), _t(w.imag)

    # ---- 解方程 / 逆 / 行列式（可微：det/inv/solve） ----
    @staticmethod
    def det(A):
        """torch.linalg.det(A)：方阵行列式（标量）。可微（d det = det · A^{-T}）。"""
        a = _as_tensor(A)
        if getattr(a, "device", "cpu") == "cuda":
            return _det_cuda(a)
        an = _np(a)
        if an.ndim != 2 or an.shape[0] != an.shape[1]:
            raise RuntimeError("linalg.det: 需要方阵，收到 %s" % (tuple(a.shape),))
        d = float(np.linalg.det(an))
        need = bool(a.requires_grad)
        out = Tensor(np.asarray(d, np.float32), requires_grad=need, _parents=(a,) if need else ())
        if need:
            def bw(g, grads):
                gg = float(np.asarray(g).reshape(-1)[0])
                inv = np.linalg.inv(an)
                _acc(grads, a, (gg * d * inv.T).astype(np.float32))
            out._backward = bw
        return out

    @staticmethod
    def inv(A):
        """torch.linalg.inv(A)：方阵逆。可微（dA = −A^{-T} g A^{-T}）。"""
        a = _as_tensor(A)
        if getattr(a, "device", "cpu") == "cuda":
            return _inv_cuda(a)
        an = _np(a)
        if an.ndim != 2 or an.shape[0] != an.shape[1]:
            raise RuntimeError("linalg.inv: 需要方阵，收到 %s" % (tuple(a.shape),))
        try:
            ai = np.linalg.inv(an)
        except Exception as e:
            raise RuntimeError("linalg.inv: 矩阵奇异不可逆（%s）" % (e,) + "。修法：检查秩或用 pinv")
        need = bool(a.requires_grad)
        out = Tensor(np.ascontiguousarray(ai.astype(np.float32)), requires_grad=need,
                     _parents=(a,) if need else ())
        if need:
            def bw(g, grads):
                gg = np.asarray(g, np.float64)
                dx = -(ai.T @ gg @ ai.T)
                _acc(grads, a, dx.astype(np.float32))
            out._backward = bw
        return out

    @staticmethod
    def solve(A, B, left=True):
        """torch.linalg.solve(A, B)：解 AX = B（left=True）或 XA = B（left=False）；B 可为 1-D (rhs) 或 2-D。可微。"""
        a = _as_tensor(A); b = _as_tensor(B)
        if getattr(a, "device", "cpu") == "cuda" or getattr(b, "device", "cpu") == "cuda":
            return _solve_cuda(a, b, left)
        an = _np(a); bn = _np(b)
        if an.ndim != 2 or an.shape[0] != an.shape[1]:
            raise RuntimeError("linalg.solve: A 需要方阵，收到 %s" % (tuple(a.shape),))
        if not left:
            # R169: X A = B —— X = solve(A^T, B^T)^T；B 需 2-D (k, n)
            if bn.ndim != 2 or bn.shape[1] != an.shape[0]:
                raise RuntimeError("linalg.solve(left=False): B 需要 2-D (k, n)，n=A.shape[0]=%d；收到 %s"
                                   % (an.shape[0], tuple(bn.shape),))
            try:
                x = np.linalg.solve(an.T, bn.T).T
            except Exception as e:
                raise RuntimeError("linalg.solve: 矩阵奇异或形状不符（%s）" % (e,)
                                   + "。修法：检查 A 是否可逆、B 形状是否匹配")
            need = bool(a.requires_grad or b.requires_grad)
            out = Tensor(np.ascontiguousarray(x.astype(np.float32)), requires_grad=need,
                         _parents=(a, b) if need else ())
            if need:
                def bw(g, grads):
                    gg = np.asarray(g, np.float64)
                    an_inv = np.linalg.inv(an)
                    if a.requires_grad:
                        _acc(grads, a, -(x.T @ gg @ an_inv.T).astype(np.float32))
                    if b.requires_grad:
                        _acc(grads, b, (gg @ an_inv.T).astype(np.float32))
                out._backward = bw
            return out
        try:
            x = np.linalg.solve(an, bn)
        except Exception as e:
            raise RuntimeError("linalg.solve: 矩阵奇异或形状不符（%s）" % (e,)
                               + "。修法：检查 A 是否可逆、B 形状是否匹配")
        need = bool(a.requires_grad or b.requires_grad)
        out = Tensor(np.ascontiguousarray(x.astype(np.float32)), requires_grad=need,
                     _parents=(a, b) if need else ())
        if need:
            def bw(g, grads):
                gg = np.asarray(g, np.float64)
                an_inv_T = np.linalg.inv(an).T
                if a.requires_grad:
                    if gg.ndim == 1:
                        gx = gg.reshape(-1, 1) @ x.reshape(1, -1)
                    else:
                        gx = gg @ x.T
                    _acc(grads, a, -(an_inv_T @ gx).astype(np.float32))
                if b.requires_grad:
                    _acc(grads, b, (an_inv_T @ gg).astype(np.float32))
            out._backward = bw
        return out

    @staticmethod
    def lstsq(A, B, rcond=None):
        """torch.linalg.lstsq(A, B)：返回 (solution, residuals, rank, singular_values) 的简化版：
        实际返回 torch 的 namedtuple 风格结果对象：.solution/.residuals/.rank/.singular_values。
        不可微（值对齐 numpy）。
        """
        if getattr(A, "device", "cpu") == "cuda" or getattr(B, "device", "cpu") == "cuda":
            r = _LinalgNamespace.lstsq(_cuda_of(A), _cuda_of(B), rcond)
            r.solution = r.solution.cuda()
            r.residuals = r.residuals.cuda()
            r.singular_values = r.singular_values.cuda()
            return r
        an = _np(A); bn = _np(B)
        x, resid, rank, s = np.linalg.lstsq(an, bn, rcond=rcond)
        class _LstsqResult(object):
            pass
        r = _LstsqResult()
        r.solution = _t(x)
        r.residuals = _t(np.asarray(resid, np.float32))
        r.rank = int(rank)
        r.singular_values = _t(s)
        return r

    @staticmethod
    def pinv(A, rcond=None):
        """torch.linalg.pinv(A)：伪逆。不可微（值对齐 numpy）。"""
        if getattr(A, "device", "cpu") == "cuda":
            return _LinalgNamespace.pinv(_cuda_of(A), rcond).cuda()
        return _t(np.linalg.pinv(_np(A), rcond=rcond if rcond is not None else 1e-15))

    @staticmethod
    def matrix_rank(A, rtol=None):
        """torch.linalg.matrix_rank(A)：矩阵秩（int 标量 Tensor）。不可微。"""
        if getattr(A, "device", "cpu") == "cuda":
            r = _LinalgNamespace.matrix_rank(_cuda_of(A), rtol=rtol)
            from . import _cuda as _cuda_fn, _wrap_dtype
            rt = _cuda_fn()
            rv = np.asarray(r.to_numpy()).reshape(-1)[0]
            return Tensor._from_gpu(rt.h2d(np.asarray(rv, np.float32)),
                                    dtype=_wrap_dtype(np.dtype("int64")))
        a = np.asarray(_np(A))
        if a.ndim == 1:
            r = int(np.linalg.matrix_rank(a.reshape(1, -1)))
        else:
            r = int(np.linalg.matrix_rank(a))
        from . import int64 as _i64
        return Tensor(np.asarray(r, np.int64), dtype=_i64)

    @staticmethod
    def slogdet(A):
        """torch.linalg.slogdet(A)：返回 (sign, logabsdet)。不可微。"""
        if getattr(A, "device", "cpu") == "cuda":
            return tuple(x.cuda() for x in _LinalgNamespace.slogdet(_cuda_of(A)))
        s, l = np.linalg.slogdet(_np(A))
        return _t(np.asarray(s)), _t(np.asarray(l))


linalg = _LinalgNamespace()
