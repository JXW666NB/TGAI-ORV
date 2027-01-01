# -*- coding: utf-8 -*-
"""优化器逐元素更新（参考实现）：同 `cuda.py` 的 adamw_update / muon_momentum 计算顺序。"""
import numpy as np


class OptimMixin:
    def adamw(self, p, g, m, v, b1, omb1, b2, omb2, lr, wd_lr, eps, bc1, bc2, do_wd):
        """原地更新 p/m/v：可选 decoupled wd → m/v → bias-correct → 参数步。"""
        n = int(p.n)
        if int(g.n) != n or int(m.n) != n or int(v.n) != n:
            raise ValueError("adamw 长度不一致: p=%d g=%d m=%d v=%d" % (n, g.n, m.n, v.n))
        if n <= 0:
            return None
        f = np.float32
        pi = p.arr.reshape(-1).astype(f)
        gi = g.arr.reshape(-1).astype(f)
        mi = m.arr.reshape(-1).astype(f)
        vi = v.arr.reshape(-1).astype(f)
        if do_wd:
            pi = pi - f(wd_lr) * pi
        mi = f(b1) * mi + f(omb1) * gi
        vi = f(b2) * vi + f(omb2) * (gi * gi)
        mh = mi / f(bc1)
        vh = vi / f(bc2)
        step = f(lr) * mh / (np.sqrt(vh) + f(eps))
        pi = pi - step
        p.arr.reshape(-1)[...] = pi
        m.arr.reshape(-1)[...] = mi
        v.arr.reshape(-1)[...] = vi
        return None

    def muon_momentum(self, p, g, buf, u, mom, wd_lr, do_wd, nesterov):
        """原地写 p（可选 wd）与 buf；u = g + mom*buf（nesterov）或 buf。"""
        n = int(p.n)
        if int(g.n) != n or int(buf.n) != n or int(u.n) != n:
            raise ValueError("muon_momentum 长度不一致: p=%d g=%d buf=%d u=%d"
                             % (n, g.n, buf.n, u.n))
        if n <= 0:
            return None
        f = np.float32
        pa = p.arr.reshape(-1)
        ga = g.arr.reshape(-1).astype(f)
        ba = buf.arr.reshape(-1)
        ua = u.arr.reshape(-1)
        if do_wd:
            pa[...] = pa - f(wd_lr) * pa
        bnew = f(mom) * ba + ga
        ba[...] = bnew
        ua[...] = (ga + f(mom) * bnew) if nesterov else bnew
        return None
