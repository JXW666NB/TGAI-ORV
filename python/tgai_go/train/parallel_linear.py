# -*- coding: utf-8 -*-
"""Tensor-parallel linear-layer math on top of ProcessGroup (M4 seed 2) — R62.

Reference (numpy) implementations for the two standard TP linear patterns,
used to lock the same-math contract of the ProcessGroup interface before
building ORV-autograd / engine wrappers:

* column parallel: weight [out,in] split along out dim; input replicated.
  forward: local y_r = x @ W_r.T (+b_r); full y = concat_r(y_r, last dim).
  backward: grad_x = sum_r (g_r @ W_r)   [all_reduce]
            grad_W_r = g_r.T @ x; grad_b_r = sum_rows(g_r).
* row parallel: weight [out,in] split along in dim; input split along last dim.
  forward: partial_r = x_r @ W_r.T; y = sum_r partial_r (+bias on rank 0) [all_reduce].
  backward: grad_x_r = g @ W_r (local chunk); grad_W_r = g.T @ x_r;
            grad_b = sum_rows(g) (rank 0).

These functions do NOT attach ORV autograd; they are protocol/math references
(numpy + ProcessGroup).  Inputs are numpy arrays; `weight` is the full weight
passed to each rank (it slices its own shard).  Real distributed/GPU execution
and autograd wrappers remain future work.
"""
import time

import numpy as np

from . import Tensor, _as_tensor

__all__ = ["column_parallel_linear", "column_parallel_backward",
           "row_parallel_linear", "row_parallel_backward",
           "run_multiprocess_tp_selftest",
           "column_parallel_linear_tensor", "row_parallel_linear_tensor",
           "run_multiprocess_tp_train_selftest"]


def _chunk(group, total, what):
    if total % group.world_size != 0:
        raise ValueError("%s 维度 %d 不能被 world_size=%d 整除"
                         % (what, total, group.world_size))
    n = total // group.world_size
    return slice(group.rank * n, (group.rank + 1) * n), n


def column_parallel_linear(x, weight, bias, group):
    """Local output shard [N, out/world] (no communication)."""
    x = np.asarray(x); weight = np.asarray(weight)
    sl, n = _chunk(group, weight.shape[0], "列并行输出")
    y = x @ weight[sl].T
    if bias is not None:
        y = y + np.asarray(bias)[sl]
    return y


def column_parallel_backward(x, weight, grad_local, group, need_bias=True):
    """Returns (grad_x full, grad_weight_local, grad_bias_local or None)."""
    x = np.asarray(x); weight = np.asarray(weight); g = np.asarray(grad_local)
    sl, n = _chunk(group, weight.shape[0], "列并行输出")
    if g.shape[-1] != n:
        raise ValueError("column_parallel_backward: grad_local 最后一维 %d != out/world %d"
                         % (g.shape[-1], n))
    w_local = weight[sl]
    gx_part = g @ w_local
    gx = group.all_reduce(gx_part, op="sum")          # replicated x: sum over output shards
    gw_local = g.T @ x
    gb_local = g.sum(axis=0) if need_bias else None
    return gx, gw_local, gb_local


def row_parallel_linear(x_local, weight_local, bias, group):
    """Return full output [N, out] on all ranks (all_reduce sum of partials)."""
    x_local = np.asarray(x_local); weight_local = np.asarray(weight_local)
    if x_local.shape[-1] != weight_local.shape[1]:
        raise ValueError("row_parallel_linear: x_local 最后一维 %d != weight_local in-dim %d"
                         % (x_local.shape[-1], weight_local.shape[1]))
    partial = x_local @ weight_local.T
    out = group.all_reduce(partial, op="sum")
    if bias is not None:          # bias is replicated on every rank
        out = out + np.asarray(bias)
    return out


def row_parallel_backward(x_local, weight_local, grad_out, group, need_bias=True):
    """Returns (grad_x_local, grad_weight_local, grad_bias on rank0 or None)."""
    x_local = np.asarray(x_local); weight_local = np.asarray(weight_local)
    g = np.asarray(grad_out)
    if x_local.shape[-1] != weight_local.shape[1]:
        raise ValueError("row_parallel_backward: x_local 最后一维 %d != weight_local in-dim %d"
                         % (x_local.shape[-1], weight_local.shape[1]))
    gx_local = g @ weight_local
    gw_local = g.T @ x_local
    gb = g.sum(axis=0) if (need_bias and group.rank == 0) else None
    return gx_local, gw_local, gb


def _mp_tp_worker(rank, world, queues, barrier, out_q, data):
    try:
        from .process_group import MultiProcessGroup
        gp = MultiProcessGroup(rank, world, queues, barrier)
        x, W, b, g = data
        ycol = column_parallel_linear(x, W, b, gp)
        oc = W.shape[0] // world
        gx_col, gw_col, gb_col = column_parallel_backward(
            x, W, g[:, rank * oc:(rank + 1) * oc], gp)
        ic = W.shape[1] // world
        xl = x[:, rank * ic:(rank + 1) * ic]
        wl = W[:, rank * ic:(rank + 1) * ic]
        yrow = row_parallel_linear(xl, wl, b, gp)
        gx_row, gw_row, gb_row = row_parallel_backward(xl, wl, g, gp)
        gp.barrier()
        out_q.put((rank, {"ok": True, "ycol": ycol.tolist(), "gx_col": gx_col.tolist(),
                          "gw_col": gw_col.tolist(), "gb_col": gb_col.tolist(),
                          "yrow": yrow.tolist(), "gx_row": gx_row.tolist(),
                          "gw_row": gw_row.tolist(),
                          "gb_row": None if gb_row is None else gb_row.tolist()}))
    except BaseException as exc:                     # noqa: BLE001
        out_q.put((rank, {"ok": False, "err": "%s: %s" % (type(exc).__name__, str(exc)[:200])}))


def run_multiprocess_tp_selftest(world_size=2, timeout=60.0):
    """Spawn CPU processes; run column/row TP forward+backward over MultiProcessGroup.

    Deterministic data (seed 77): x [3,8], W [8,8], b [8], g [3,8] float32.
    Returns rank-ordered lists of local outputs/grads (see _mp_tp_worker keys).
    """
    import multiprocessing as mp
    world_size = int(world_size)
    if world_size < 1:
        raise ValueError("world_size 必须 >= 1")
    rng = np.random.default_rng(77)
    data = (rng.normal(0, .5, (3, 8)).astype(np.float32),
            rng.normal(0, .5, (8, 8)).astype(np.float32),
            rng.normal(0, .2, (8,)).astype(np.float32),
            rng.normal(0, .5, (3, 8)).astype(np.float32))
    ctx = mp.get_context("spawn")
    queues = [ctx.Queue() for _ in range(world_size)]
    barrier = ctx.Barrier(world_size)
    out_q = ctx.Queue()
    ps = [ctx.Process(target=_mp_tp_worker,
                      args=(r, world_size, queues, barrier, out_q, data))
          for r in range(world_size)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(timeout)
    alive = [p for p in ps if p.is_alive()]
    if alive:
        for p in alive:
            p.terminate()
        for p in alive:
            p.join(5)
        raise RuntimeError("TP multiprocess selftest 超时（%ss）" % timeout)
    out = {}
    for _ in range(world_size):
        try:
            r, v = out_q.get(timeout=5)
        except Exception as exc:                     # noqa: BLE001
            raise RuntimeError("TP multiprocess selftest 未收到结果: %r；exitcodes=%s"
                               % (exc, [p.exitcode for p in ps]))
        out[int(r)] = v
    return [out[r] for r in range(world_size)]


# ===========================================================================
# R99: tensor-parallel linear wired to ORV autograd (CPU host, ProcessGroup)
# ===========================================================================


def _tp_np(t, name="tensor"):
    if getattr(t, "device", "cpu") != "cpu":
        raise NotImplementedError(
            "TP autograd wrapper 目前只支持 CPU ORV Tensor（host 参考实现）")
    return np.asarray(t.data, np.float32)


def _tp_acc(grads, node, g):
    g = np.asarray(g, np.float32)
    old = grads.get(id(node))
    grads[id(node)] = g if old is None else old + g


def column_parallel_linear_tensor(x, weight_local, bias_local, group):
    """ORV-autograd column-parallel TP linear (host CPU reference).

    x: replicated [N, in] Tensor; weight_local: [out/world, in] shard;
    bias_local: [out/world] shard or None.  Returns local output shard
    [N, out/world].  Backward: grad_x = all_reduce(g @ W_local, sum);
    grad_W_local = g.T @ x; grad_b_local = sum_rows(g).
    """
    x = _as_tensor(x); weight_local = _as_tensor(weight_local)
    if bias_local is not None:
        bias_local = _as_tensor(bias_local)
    x_np = _tp_np(x); w_np = _tp_np(weight_local)
    if x_np.ndim < 2 or w_np.shape[1] != x_np.shape[-1]:
        raise ValueError("column_parallel_linear_tensor: x 最后一维 %d != weight_local 输入维 %d"
                         % (x_np.shape[-1], w_np.shape[1]))
    y = x_np @ w_np.T
    if bias_local is not None:
        b_np = _tp_np(bias_local)
        if b_np.shape != (w_np.shape[0],):
            raise ValueError("bias_local 形状 %s != (%d,)" % (b_np.shape, w_np.shape[0]))
        y = y + b_np
    need = bool(x.requires_grad or weight_local.requires_grad
                or (bias_local is not None and bias_local.requires_grad))
    parents = (x, weight_local) + ((bias_local,) if bias_local is not None else ())
    out = Tensor(np.ascontiguousarray(y, np.float32), requires_grad=need, _parents=parents)
    if need:
        def bw(g, grads):
            gg = np.asarray(g, np.float32)
            if x.requires_grad:
                gx = np.asarray(group.all_reduce(gg @ w_np, op="sum"), np.float32)
                _tp_acc(grads, x, gx)
            if weight_local.requires_grad:
                _tp_acc(grads, weight_local, gg.T @ x_np)
            if bias_local is not None and bias_local.requires_grad:
                _tp_acc(grads, bias_local, gg.sum(axis=0))
        out._backward = bw
    return out


def row_parallel_linear_tensor(x_local, weight_local, bias, group):
    """ORV-autograd row-parallel TP linear (host CPU reference).

    x_local: [N, in/world] input shard; weight_local: [out, in/world] shard;
    bias: full [out] (replicated) or None.  Returns full [N, out] output
    (all_reduce(sum) of partials + bias).  Backward: grad_x_local = g @ W_local;
    grad_W_local = g.T @ x_local; grad_bias = sum_rows(g) (same value on all
    ranks because g is replicated after the forward all_reduce).
    """
    x_local = _as_tensor(x_local); weight_local = _as_tensor(weight_local)
    if bias is not None:
        bias = _as_tensor(bias)
    x_np = _tp_np(x_local); w_np = _tp_np(weight_local)
    if x_np.ndim < 2 or w_np.shape[1] != x_np.shape[-1]:
        raise ValueError("row_parallel_linear_tensor: x_local 最后一维 %d != weight_local 输入维 %d"
                         % (x_np.shape[-1], w_np.shape[1]))
    partial = x_np @ w_np.T
    y = np.asarray(group.all_reduce(partial, op="sum"), np.float32)
    if bias is not None:
        b_np = _tp_np(bias)
        if b_np.shape != (w_np.shape[0],):
            raise ValueError("bias 形状 %s != (%d,)" % (b_np.shape, w_np.shape[0]))
        y = y + b_np
    need = bool(x_local.requires_grad or weight_local.requires_grad
                or (bias is not None and bias.requires_grad))
    parents = (x_local, weight_local) + ((bias,) if bias is not None else ())
    out = Tensor(np.ascontiguousarray(y, np.float32), requires_grad=need, _parents=parents)
    if need:
        def bw(g, grads):
            gg = np.asarray(g, np.float32)
            if x_local.requires_grad:
                _tp_acc(grads, x_local, gg @ w_np)
            if weight_local.requires_grad:
                _tp_acc(grads, weight_local, gg.T @ x_np)
            if bias is not None and bias.requires_grad:
                _tp_acc(grads, bias, gg.sum(axis=0))
        out._backward = bw
    return out


_TP_D, _TP_H, _TP_O = 8, 16, 4


def _tp_init_full(seed=0):
    rng = np.random.default_rng(int(seed))
    return [rng.normal(0, .4, (_TP_H, _TP_D)).astype(np.float32),
            np.zeros(_TP_H, np.float32),
            rng.normal(0, .4, (_TP_O, _TP_H)).astype(np.float32),
            np.zeros(_TP_O, np.float32)]


def _tp_batches(steps, per_step_batch=4, seed=11):
    rng = np.random.default_rng(int(seed))
    out = []
    for _ in range(int(steps)):
        out.append((rng.normal(0, 1, (per_step_batch, _TP_D)).astype(np.float32),
                    rng.normal(0, 1, (per_step_batch, _TP_O)).astype(np.float32)))
    return out


def _tp_full_loss(params, x_np, y_np):
    import tgai_go.train as T
    W1, b1, W2, b2 = params
    xt = T.tensor(np.asarray(x_np, np.float32))
    yt = T.tensor(np.asarray(y_np, np.float32))
    h = T.functional.tanh(xt @ W1.T + b1)
    out = h @ W2.T + b2
    d = out - yt
    return (d * d).mean()


def _mp_tp_train_worker(rank, world, queues, barrier, out_q, data):
    try:
        import os
        import tgai_go.train as T
        from .process_group import MultiProcessGroup
        gp = MultiProcessGroup(rank, world, queues, barrier)
        W1f, b1f, W2f, b2f = data["init"]
        H, D = W1f.shape
        O = W2f.shape[0]
        hs = H // world
        ic = W2f.shape[1] // world
        if hs * world != H or ic * world != W2f.shape[1]:
            raise ValueError("TP 维度不能被 world_size 整除")
        w1l = T.tensor(W1f[rank * hs:(rank + 1) * hs].copy(), requires_grad=True)
        b1l = T.tensor(b1f[rank * hs:(rank + 1) * hs].copy(), requires_grad=True)
        w2l = T.tensor(W2f[:, rank * ic:(rank + 1) * ic].copy(), requires_grad=True)
        b2 = T.tensor(b2f.copy(), requires_grad=True)
        plist = [w1l, b1l, w2l, b2]
        opt = T.optim.AdamW(plist, lr=float(data["lr"]), betas=(0.9, 0.95),
                            weight_decay=0.0)
        steps = int(data["steps"])
        losses = []
        grad0 = None
        for s in range(steps):
            for p in plist:
                p.grad = None
            x, y = data["batches"][s]
            xt = T.tensor(x.copy()); yt = T.tensor(y.copy())
            h = T.functional.tanh(column_parallel_linear_tensor(xt, w1l, b1l, gp))
            out = row_parallel_linear_tensor(h, w2l, b2, gp)
            d = out - yt
            loss = (d * d).mean()
            loss.backward()
            losses.append(float(np.asarray(loss.to_numpy(), np.float32).reshape(-1)[0]))
            if s == 0:
                grad0 = [np.asarray(p.grad, np.float32).tolist() for p in plist]
            opt.step()
        gp.barrier()
        out_q.put((rank, {"ok": True, "pid": os.getpid(), "losses": losses,
                          "grad0": grad0,
                          "params": [np.asarray(p.data, np.float32).tolist() for p in plist]}))
    except BaseException as exc:                     # noqa: BLE001
        out_q.put((rank, {"ok": False, "err": "%s: %s" % (type(exc).__name__, str(exc)[:200])}))


def _tp_baseline(init, batches, steps, lr):
    """Single-process full (non-TP) MLP with ORV autograd + T.optim.AdamW."""
    import tgai_go.train as T
    params = [T.tensor(np.asarray(w, np.float32).copy(), requires_grad=True) for w in init]
    opt = T.optim.AdamW(params, lr=float(lr), betas=(0.9, 0.95), weight_decay=0.0)
    losses = []
    grad0 = None
    for s in range(int(steps)):
        for p in params:
            p.grad = None
        x, y = batches[s]
        loss = _tp_full_loss(params, x, y)
        loss.backward()
        losses.append(float(np.asarray(loss.to_numpy(), np.float32).reshape(-1)[0]))
        if s == 0:
            grad0 = [np.asarray(p.grad, np.float32).copy() for p in params]
        opt.step()
    return losses, [np.asarray(p.data, np.float32).copy() for p in params], grad0


def run_multiprocess_tp_train_selftest(world_size=2, steps=2, lr=0.01, timeout=120.0):
    """2-process tensor-parallel MLP training with ORV autograd.

    W1 rows / b1 sharded by output dim (column-parallel), W2 columns sharded by
    input dim (row-parallel, all_reduce sum), b2 replicated.  All ranks see the
    same data.  Gradients (step 1) and 2 AdamW steps are compared against a
    single-process full MLP with the same init/data/optimizer.
    """
    import multiprocessing as mp
    world_size = int(world_size)
    if world_size < 1:
        raise ValueError("world_size 必须 >= 1")
    init = _tp_init_full()
    batches = _tp_batches(steps)
    data = {"init": init, "batches": batches, "steps": int(steps), "lr": float(lr)}
    ctx = mp.get_context("spawn")
    queues = [ctx.Queue() for _ in range(world_size)]
    barrier = ctx.Barrier(world_size)
    out_q = ctx.Queue()
    ps = [ctx.Process(target=_mp_tp_train_worker,
                      args=(r, world_size, queues, barrier, out_q, data))
          for r in range(world_size)]
    for p in ps:
        p.start()
    out = {}
    deadline = time.time() + float(timeout)
    while len(out) < world_size and time.time() < deadline:
        try:
            r, v = out_q.get(timeout=0.5)
            out[int(r)] = v
        except Exception:                            # noqa: BLE001
            if all(not p.is_alive() for p in ps):
                break
    for p in ps:
        p.join(5)
    alive = [p for p in ps if p.is_alive()]
    if alive:
        for p in alive:
            p.terminate()
        for p in alive:
            p.join(5)
        raise RuntimeError("TP autograd train selftest 超时（%ss）" % timeout)
    missing = [r for r in range(world_size) if r not in out]
    if missing:
        raise RuntimeError("TP autograd train selftest 未收到结果: missing=%r；exitcodes=%s"
                           % (missing, [p.exitcode for p in ps]))
    if not all(out[r].get("ok") for r in range(world_size)):
        raise RuntimeError("TP autograd train worker 失败: %r"
                           % [out[r].get("err") for r in range(world_size)])
    base_losses, base_params, base_grad0 = _tp_baseline(init, batches, steps, lr)
    rr = [out[r] for r in range(world_size)]
    W1f, b1f, W2f, b2f = init
    H, D = W1f.shape
    O = W2f.shape[0]
    hs = H // world_size
    ic = W2f.shape[1] // world_size
    # reconstruct TP params/grads from rank shards (rank order = shard order)
    rec_W1 = np.concatenate([np.asarray(r["params"][0], np.float32) for r in rr], axis=0)
    rec_b1 = np.concatenate([np.asarray(r["params"][1], np.float32) for r in rr], axis=0)
    rec_W2 = np.concatenate([np.asarray(r["params"][2], np.float32) for r in rr], axis=1)
    rec_b2 = np.asarray(rr[0]["params"][3], np.float32)
    grec_W1 = np.concatenate([np.asarray(r["grad0"][0], np.float32) for r in rr], axis=0)
    grec_b1 = np.concatenate([np.asarray(r["grad0"][1], np.float32) for r in rr], axis=0)
    grec_W2 = np.concatenate([np.asarray(r["grad0"][2], np.float32) for r in rr], axis=1)
    grec_b2 = np.asarray(rr[0]["grad0"][3], np.float32)

    def _rel(a, b):
        a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
        return float(np.abs(a - b).max() / max(1e-9, float(np.abs(b).max())))

    max_param_rel = max(_rel(rec_W1, base_params[0]), _rel(rec_b1, base_params[1]),
                        _rel(rec_W2, base_params[2]), _rel(rec_b2, base_params[3]))
    max_grad_rel = max(_rel(grec_W1, base_grad0[0]), _rel(grec_b1, base_grad0[1]),
                       _rel(grec_W2, base_grad0[2]), _rel(grec_b2, base_grad0[3]))
    losses_mean = np.mean(np.asarray([r["losses"] for r in rr], np.float64), axis=0)
    loss_rel = float(np.abs(losses_mean - np.asarray(base_losses)).max()
                     / max(1e-9, float(np.abs(base_losses).max())))
    return {
        "world_size": world_size, "steps": int(steps), "lr": float(lr),
        "rank_results": rr,
        "baseline": {"losses": base_losses, "params": base_params},
        "losses_mean": [float(x) for x in losses_mean],
        "loss_rel": loss_rel, "max_grad_rel": max_grad_rel,
        "max_param_rel": max_param_rel,
        "rec_W1": rec_W1, "rec_W2": rec_W2, "base_grad0": base_grad0,
        "grad0_W1": grec_W1, "grad0_W2": grec_W2,
    }
