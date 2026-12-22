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
import numpy as np

__all__ = ["zero1_adam_step", "run_multiprocess_zero1_selftest"]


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
