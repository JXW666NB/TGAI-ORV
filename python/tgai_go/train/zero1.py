# -*- coding: utf-8 -*-
"""ZeRO-1-style optimizer-state sharding reference on top of ProcessGroup (M4 / R70).

Each rank holds the full parameter array (replicated) but only owns one
contiguous flat shard of Adam's m/v state.  One step:

  1. flatten local gradients → pad to world*chunk → reduce_scatter(mean)
     (each rank gets the averaged gradient for its shard);
  2. Adam update on that shard only (optimizer state is 1/world of full Adam);
  3. all_gather updated parameter shards to rebuild the replicated full params.

This is a numpy reference protocol for the ZeRO-1 math (no ORV autograd/GPU);
it uses the same collective contract as dist.DataParallel (grad mean = sum/world).
"""
import os
import time

import numpy as np

__all__ = ["zero1_adam_step", "run_multiprocess_zero1_selftest",
           "zero1_adam_step_tensors", "run_multiprocess_zero1_train_selftest"]


def _flat(arrs):
    return np.concatenate([np.asarray(a, np.float32).reshape(-1) for a in arrs]) if arrs \
        else np.zeros(0, np.float32)


def _split(flat, shapes):
    out = []
    off = 0
    for s in shapes:
        n = int(np.prod(s)) if len(s) else 1
        out.append(flat[off:off + n].reshape(s).copy())
        off += n
    if off != flat.size:
        raise ValueError("shape 列表总元素 %d != flat.size %d" % (off, flat.size))
    return out


def zero1_adam_step(params, grads, lr, group, state=None, step=None,
                    beta1=0.9, beta2=0.999, eps=1e-8):
    """One ZeRO-1 Adam step.

    params: list of full numpy arrays (same on all ranks, will not be mutated).
    grads:  list of full arrays (per-rank local grads; averaged across ranks).
    state:  None or dict from previous call on this rank (m/v are local shard).
    Returns (new_params list, new_state dict).  All ranks must call together.
    """
    if len(params) != len(grads):
        raise ValueError("params/grads 数量不一致: %d vs %d" % (len(params), len(grads)))
    shapes = [np.asarray(p).shape for p in params]
    for i, (p, g) in enumerate(zip(params, grads)):
        if np.asarray(p).shape != np.asarray(g).shape:
            raise ValueError("param[%d] 与 grad 形状不一致: %s vs %s"
                             % (i, np.asarray(p).shape, np.asarray(g).shape))
    flat_p = _flat(params)
    flat_g = _flat(grads)
    total = int(flat_p.size)
    W = int(group.world_size)
    chunk = (total + W - 1) // W
    pad = chunk * W - total
    if state is not None:
        if int(state.get("chunk", -1)) != chunk or int(state.get("total", -1)) != total:
            raise ValueError("state 与当前参数分片不一致: chunk=%r total=%r"
                             % (state.get("chunk"), state.get("total")))
        if int(state.get("step", 0)) + 1 != (int(step) if step is not None else
                                              int(state.get("step", 0)) + 1):
            raise ValueError("state.step 与 step 参数不一致")
        m = np.asarray(state["m"], np.float32).copy()
        v = np.asarray(state["v"], np.float32).copy()
        st = int(step) if step is not None else int(state["step"]) + 1
        if m.size != chunk or v.size != chunk:
            raise ValueError("state m/v 长度 != chunk")
    else:
        m = np.zeros(chunk, np.float32)
        v = np.zeros(chunk, np.float32)
        st = 1 if step is None else int(step)
    if st < 1:
        raise ValueError("Adam step 必须 >= 1")
    gp = np.concatenate([flat_g, np.zeros(pad, np.float32)])
    g_shard = np.asarray(group.reduce_scatter(gp, op="mean"), np.float32)
    if g_shard.shape != (chunk,):
        raise ValueError("reduce_scatter 返回形状异常: %s" % (g_shard.shape,))
    m = beta1 * m + (1.0 - beta1) * g_shard
    v = beta2 * v + (1.0 - beta2) * (g_shard * g_shard)
    mhat = m / np.float32(1.0 - beta1 ** st)
    vhat = v / np.float32(1.0 - beta2 ** st)
    p_pad = np.concatenate([flat_p, np.zeros(pad, np.float32)])
    p_shard = p_pad[group.rank * chunk:(group.rank + 1) * chunk].copy()
    p_new = p_shard - np.float32(lr) * mhat / (np.sqrt(vhat) + np.float32(eps))
    chunks = group.all_gather(p_new)
    flat_new = np.concatenate([np.asarray(c, np.float32) for c in chunks])[:total]
    new_params = _split(flat_new, shapes)
    return new_params, {"m": m, "v": v, "step": st, "chunk": chunk, "total": total}


def _mp_zero1_worker(rank, world, queues, barrier, out_q, data):
    try:
        from .process_group import MultiProcessGroup
        gp = MultiProcessGroup(rank, world, queues, barrier)
        params, gs = data
        new_params, state = zero1_adam_step(params, gs[rank], 0.01, gp)
        gp.barrier()
        out_q.put((rank, {"ok": True,
                          "params": [np.asarray(p).tolist() for p in new_params],
                          "m": state["m"].tolist(), "v": state["v"].tolist(),
                          "step": state["step"], "chunk": state["chunk"],
                          "total": state["total"]}))
    except BaseException as exc:                     # noqa: BLE001
        out_q.put((rank, {"ok": False, "err": "%s: %s" % (type(exc).__name__, str(exc)[:200])}))


def run_multiprocess_zero1_selftest(world_size=2, timeout=60.0):
    """Spawn CPU processes; run one zero1_adam_step over MultiProcessGroup.

    Deterministic data (seed 78): params [(5,), (2,3)], per-rank grads = base + rank noise.
    Returns rank-ordered (params list, m, v, step, chunk, total).
    """
    import multiprocessing as mp
    world_size = int(world_size)
    if world_size < 1:
        raise ValueError("world_size 必须 >= 1")
    rng = np.random.default_rng(78)
    shapes = [(5,), (2, 3)]
    params = [rng.normal(0, .5, s).astype(np.float32) for s in shapes]
    base = [rng.normal(0, .5, s).astype(np.float32) for s in shapes]
    gs = [[base[i] + rng.normal(0, .1, s).astype(np.float32) for i, s in enumerate(shapes)]
          for _ in range(world_size)]
    data = (params, gs)
    ctx = mp.get_context("spawn")
    queues = [ctx.Queue() for _ in range(world_size)]
    barrier = ctx.Barrier(world_size)
    out_q = ctx.Queue()
    ps = [ctx.Process(target=_mp_zero1_worker,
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
        raise RuntimeError("ZeRO-1 multiprocess selftest 超时（%ss）" % timeout)
    out = {}
    for _ in range(world_size):
        try:
            r, v = out_q.get(timeout=5)
        except Exception as exc:                     # noqa: BLE001
            raise RuntimeError("ZeRO-1 multiprocess selftest 未收到结果: %r；exitcodes=%s"
                               % (exc, [p.exitcode for p in ps]))
        out[int(r)] = v
    return [out[r] for r in range(world_size)]


# ===========================================================================
# R98: ZeRO-1 wired to real ORV autograd (CPU) + 2-process data-parallel
# end-to-end training self-test (same-math vs single-process full-batch Adam).
# ===========================================================================


def zero1_adam_step_tensors(params, group, lr, state=None, step=None,
                            beta1=0.9, beta2=0.999, eps=1e-8):
    """One ZeRO-1 Adam step on ORV CPU Tensors (in-place update of ``.data``).

    Reads ``p.grad`` (numpy float32 on CPU), calls :func:`zero1_adam_step`
    (reduce_scatter(mean) → shard Adam → all_gather), then writes the new full
    parameter values back into the same ``p.data`` buffers (identity preserved).

    ``params`` must be CPU Tensors requiring grad; grads may be ``None`` (treated
    as zeros, matching "unused parameter" semantics of DP mean).
    """
    params = list(params)
    ps, gs = [], []
    for p in params:
        if getattr(p, "device", "cpu") != "cpu":
            raise NotImplementedError(
                "zero1_adam_step_tensors 只支持 CPU ORV Tensor（host 参考实现）")
        ps.append(np.asarray(p.data, np.float32))
        g = getattr(p, "grad", None)
        gs.append(np.zeros_like(ps[-1], np.float32) if g is None
                  else np.asarray(g, np.float32))
    new_ps, st = zero1_adam_step(ps, gs, lr, group, state=state, step=step,
                                 beta1=beta1, beta2=beta2, eps=eps)
    for p, np_ in zip(params, new_ps):
        p.data[...] = np_
    return st


_TOY_D, _TOY_H, _TOY_O, _TOY_PER_RANK = 8, 15, 4, 4


def _toy_init_params(seed=0, D=_TOY_D, H=_TOY_H, O=_TOY_O):
    """Tiny 2-layer MLP params: W1[H,D], b1[H], W2[O,H], b2[O] (total 199 → pads for world=2)."""
    rng = np.random.default_rng(int(seed))
    return [rng.normal(0, .4, (H, D)).astype(np.float32),
            np.zeros(H, np.float32),
            rng.normal(0, .4, (O, H)).astype(np.float32),
            np.zeros(O, np.float32)]


def _toy_data(world, steps, per_rank=_TOY_PER_RANK, seed=7,
              D=_TOY_D, O=_TOY_O):
    """Return (shards[rank][step] = (x,y), full[step] = (x_full, y_full))."""
    rng = np.random.default_rng(int(seed))
    xs, ys = [], []
    for _ in range(int(steps)):
        xs.append(rng.normal(0, 1, (world * per_rank, D)).astype(np.float32))
        ys.append(rng.normal(0, 1, (world * per_rank, O)).astype(np.float32))
    shards = [[(xs[s][r * per_rank:(r + 1) * per_rank],
                ys[s][r * per_rank:(r + 1) * per_rank])
               for s in range(int(steps))] for r in range(int(world))]
    full = [(xs[s], ys[s]) for s in range(int(steps))]
    return shards, full


def _toy_loss(params, x_np, y_np):
    """MSE loss of a 2-layer tanh MLP using ORV autograd (CPU)."""
    import tgai_go.train as T
    W1, b1, W2, b2 = params
    xt = T.tensor(np.asarray(x_np, np.float32))
    yt = T.tensor(np.asarray(y_np, np.float32))
    h = T.functional.tanh(xt @ W1.T + b1)
    out = h @ W2.T + b2
    d = out - yt
    return (d * d).mean()


def _mp_zero1_train_worker(rank, world, queues, barrier, out_q, data):
    try:
        import tgai_go.train as T
        from .process_group import MultiProcessGroup
        gp = MultiProcessGroup(rank, world, queues, barrier)
        steps = int(data["steps"])
        lr = float(data["lr"])
        params = [T.tensor(w.copy(), requires_grad=True) for w in data["init"]]
        state = None
        losses = []
        for s in range(steps):
            for p in params:
                p.grad = None
            x, y = data["shards"][rank][s]
            loss = _toy_loss(params, x, y)
            loss.backward()
            losses.append(float(np.asarray(loss.to_numpy(), np.float32).reshape(-1)[0]))
            state = zero1_adam_step_tensors(params, gp, lr, state=state)
        gp.barrier()
        out_q.put((rank, {"ok": True,
                          "pid": os.getpid(),
                          "losses": losses,
                          "params": [np.asarray(p.data, np.float32).tolist() for p in params],
                          "m": state["m"].tolist(), "v": state["v"].tolist(),
                          "step": state["step"], "chunk": state["chunk"],
                          "total": state["total"]}))
    except BaseException as exc:                     # noqa: BLE001
        out_q.put((rank, {"ok": False, "err": "%s: %s" % (type(exc).__name__, str(exc)[:200])}))


def _toy_baseline(init, full_batches, steps, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    """Single-process full-batch Adam (same update formula as zero1_adam_step)."""
    import tgai_go.train as T
    params = [T.tensor(w.copy(), requires_grad=True) for w in init]
    m = [np.zeros_like(w, np.float32) for w in init]
    v = [np.zeros_like(w, np.float32) for w in init]
    losses = []
    for t in range(1, int(steps) + 1):
        for p in params:
            p.grad = None
        x, y = full_batches[t - 1]
        loss = _toy_loss(params, x, y)
        loss.backward()
        losses.append(float(np.asarray(loss.to_numpy(), np.float32).reshape(-1)[0]))
        for i, p in enumerate(params):
            g = np.asarray(p.grad, np.float32)
            m[i] = beta1 * m[i] + (1.0 - beta1) * g
            v[i] = beta2 * v[i] + (1.0 - beta2) * (g * g)
            mhat = m[i] / np.float32(1.0 - beta1 ** t)
            vhat = v[i] / np.float32(1.0 - beta2 ** t)
            p.data[...] = p.data - np.float32(lr) * mhat / (np.sqrt(vhat) + np.float32(eps))
    return losses, [np.asarray(p.data, np.float32).copy() for p in params]


def run_multiprocess_zero1_train_selftest(world_size=2, steps=3, lr=0.01, timeout=120.0):
    """2-process CPU data-parallel training with ZeRO-1 + ORV autograd.

    Each rank owns a different batch shard, computes the ORV autograd loss and
    gradient, then ``zero1_adam_step_tensors`` (reduce_scatter mean → sharded
    Adam → all_gather).  Compared against single-process full-batch Adam:
    mean of per-rank shard losses == full-batch loss; params must match.

    Returns dict: rank_results, baseline{losses,params}, max_param_rel, loss_rel,
    state_shapes (per-rank m/v length = chunk), etc.
    """
    import multiprocessing as mp
    world_size = int(world_size)
    if world_size < 1:
        raise ValueError("world_size 必须 >= 1")
    init = _toy_init_params()
    shards, full = _toy_data(world_size, steps)
    data = {"init": init, "shards": shards, "steps": int(steps), "lr": float(lr)}
    ctx = mp.get_context("spawn")
    queues = [ctx.Queue() for _ in range(world_size)]
    barrier = ctx.Barrier(world_size)
    out_q = ctx.Queue()
    ps = [ctx.Process(target=_mp_zero1_train_worker,
                      args=(r, world_size, queues, barrier, out_q, data))
          for r in range(world_size)]
    for p in ps:
        p.start()
    # ★ 必须在 join 之前/同时抽干 out_q：结果 dict（params/m/v）可达数 KB，若父进程先
    #   join 再不读，两个子进程可能卡在 Queue.put 的 pipe 缓冲上（R98 实测 FSDP 超时）。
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
        raise RuntimeError("ZeRO-1 autograd train selftest 超时（%ss）" % timeout)
    missing = [r for r in range(world_size) if r not in out]
    if missing:
        raise RuntimeError("ZeRO-1 autograd train selftest 未收到结果: missing=%r；exitcodes=%s"
                           % (missing, [p.exitcode for p in ps]))
    if not all(out[r].get("ok") for r in range(world_size)):
        raise RuntimeError("ZeRO-1 autograd train worker 失败: %r"
                           % [out[r].get("err") for r in range(world_size)])

    base_losses, base_params = _toy_baseline(init, full, steps, lr)
    ref = np.concatenate([p.reshape(-1) for p in base_params])
    losses_mean = np.mean(np.asarray([out[r]["losses"] for r in range(world_size)],
                                     np.float64), axis=0)
    loss_rel = float(np.abs(losses_mean - np.asarray(base_losses)).max()
                     / max(1e-9, float(np.abs(base_losses).max())))
    max_param_rel = 0.0
    for r in range(world_size):
        got = np.concatenate([np.asarray(a, np.float32).reshape(-1)
                              for a in out[r]["params"]])
        rel = float(np.abs(got - ref).max() / max(1e-9, float(np.abs(ref).max())))
        max_param_rel = max(max_param_rel, rel)
    chunk = int(out[0]["chunk"]); total = int(out[0]["total"])
    return {
        "world_size": world_size, "steps": int(steps), "lr": float(lr),
        "rank_results": [out[r] for r in range(world_size)],
        "baseline": {"losses": base_losses, "params": base_params},
        "losses_mean": [float(x) for x in losses_mean],
        "loss_rel": loss_rel, "max_param_rel": max_param_rel,
        "chunk": chunk, "total": total,
        "m_sizes": [len(out[r]["m"]) for r in range(world_size)],
        "v_sizes": [len(out[r]["v"]) for r in range(world_size)],
        "n_params": len(init),
        "param_numel": int(sum(int(w.size) for w in init)),
    }
