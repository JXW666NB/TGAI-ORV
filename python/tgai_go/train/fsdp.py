# -*- coding: utf-8 -*-
"""FSDP/ZeRO-3-style flat parameter sharding reference (M4 / R72).

Each rank stores only one contiguous flat parameter shard plus Adam m/v for
that shard.  One optimizer step:

  1. ``all_gather(param_shard)`` reconstructs the full (padded) parameter vector
     — the caller would use it for forward/backward;
  2. local full gradients → pad → ``reduce_scatter(mean)`` → this rank's grad shard;
  3. Adam update on the local parameter shard with local m/v (all state sharded);
  4. return the new *local* parameter shard (no full parameter retained).

This is a numpy reference protocol for the sharding math, not FSDP hooks /
gradient checkpointing / CPU offload and not wired to ORV autograd or GPUs.
"""
import numpy as np

__all__ = ["flat_param_shard", "fsdp_adam_step", "run_multiprocess_fsdp_selftest"]


def _chunk(total, world):
    chunk = (int(total) + int(world) - 1) // int(world)
    return chunk, chunk * int(world) - int(total)


def _flat(arrs):
    return np.concatenate([np.asarray(a, np.float32).reshape(-1) for a in arrs]) if arrs \
        else np.zeros(0, np.float32)


def flat_param_shard(params, rank, world):
    """Return this rank's padded flat parameter shard (float32, length ceil(total/world))."""
    flat = _flat(params)
    chunk, pad = _chunk(flat.size, world)
    fp = np.concatenate([flat, np.zeros(pad, np.float32)])
    return np.ascontiguousarray(fp[int(rank) * chunk:(int(rank) + 1) * chunk])


def fsdp_adam_step(param_shard, shapes, local_grads, lr, group, state=None, step=None,
                   beta1=0.9, beta2=0.999, eps=1e-8):
    """One FSDP-style sharded-parameter Adam step.

    param_shard: local flat shard from ``flat_param_shard`` (or previous return).
    shapes:      full list of parameter shapes (to validate total size).
    local_grads: list of full gradient arrays on this rank (averaged across ranks).
    state:       None or previous dict {"m","v","step","chunk","total"} (local shard).
    Returns (new_local_param_shard, new_state).
    """
    shapes = [tuple(s) for s in shapes]
    total = int(sum(int(np.prod(s)) if len(s) else 1 for s in shapes))
    W = int(group.world_size)
    chunk, pad = _chunk(total, W)
    ps = np.asarray(param_shard, np.float32).reshape(-1)
    if ps.size != chunk:
        raise ValueError("param_shard 长度 %d != ceil(total/world)=%d" % (ps.size, chunk))
    if len(local_grads) != len(shapes):
        raise ValueError("local_grads 数量 %d != shapes 数量 %d" % (len(local_grads), len(shapes)))
    for i, (s, g) in enumerate(zip(shapes, local_grads)):
        if tuple(np.asarray(g).shape) != s:
            raise ValueError("local_grads[%d] 形状 %s != %s" % (i, np.asarray(g).shape, s))
    # Step 1: all-gather param shards -> full padded flat vector
    chunks = group.all_gather(ps)
    if len(chunks) != W:
        raise ValueError("all_gather 返回 %d 个 chunk，期望 %d" % (len(chunks), W))
    full_pad = np.concatenate([np.asarray(c, np.float32) for c in chunks])
    if full_pad.size != chunk * W:
        raise ValueError("all_gather 后长度 %d != chunk*world %d" % (full_pad.size, chunk * W))
    full_flat = full_pad[:total]                    # caller would use this for forward/backward
    # Step 2: gradient reduce-scatter(mean) -> local grad shard
    flat_g = _flat(local_grads)
    if flat_g.size != total:
        raise ValueError("grads 总元素 %d != total %d" % (flat_g.size, total))
    gp = np.concatenate([flat_g, np.zeros(pad, np.float32)])
    g_shard = np.asarray(group.reduce_scatter(gp, op="mean"), np.float32)
    if g_shard.shape != (chunk,):
        raise ValueError("reduce_scatter 返回形状异常: %s" % (g_shard.shape,))
    # Step 3: Adam on the local parameter shard (padded positions of last rank stay zero)
    if state is None:
        if step is not None and int(step) != 1:
            raise ValueError("state=None 时 step 只能为 1")
        m = np.zeros(chunk, np.float32); v = np.zeros(chunk, np.float32); st = 1
    else:
        if int(state.get("chunk", -1)) != chunk or int(state.get("total", -1)) != total:
            raise ValueError("state 与当前分片不一致: chunk=%r total=%r"
                             % (state.get("chunk"), state.get("total")))
        prev = int(state.get("step", 0))
        st = prev + 1 if step is None else int(step)
        if st != prev + 1:
            raise ValueError("state.step=%d 与 step=%r 不连续" % (prev, step))
        m = np.asarray(state["m"], np.float32).copy()
        v = np.asarray(state["v"], np.float32).copy()
        if m.size != chunk or v.size != chunk:
            raise ValueError("state m/v 长度 != chunk")
    m = beta1 * m + (1.0 - beta1) * g_shard
    v = beta2 * v + (1.0 - beta2) * (g_shard * g_shard)
    mhat = m / np.float32(1.0 - beta1 ** st)
    vhat = v / np.float32(1.0 - beta2 ** st)
    p_new = ps - np.float32(lr) * mhat / (np.sqrt(vhat) + np.float32(eps))
    return np.ascontiguousarray(p_new), {"m": m, "v": v, "step": st, "chunk": chunk,
                                        "total": total}


def _mp_fsdp_worker(rank, world, queues, barrier, out_q, data):
    try:
        from .process_group import MultiProcessGroup
        gp = MultiProcessGroup(rank, world, queues, barrier)
        params, shapes, gs = data
        shard = flat_param_shard(params, rank, world)
        ns, st = fsdp_adam_step(shard, shapes, gs[rank], 0.01, gp)
        full = np.concatenate([np.asarray(c, np.float32) for c in gp.all_gather(ns)])
        gp.barrier()
        out_q.put((rank, {"ok": True, "full": full.tolist(),
                          "m": st["m"].tolist(), "v": st["v"].tolist(),
                          "step": st["step"], "chunk": st["chunk"],
                          "total": st["total"], "shard_size": int(shard.size)}))
    except BaseException as exc:                     # noqa: BLE001
        out_q.put((rank, {"ok": False, "err": "%s: %s" % (type(exc).__name__, str(exc)[:200])}))


def run_multiprocess_fsdp_selftest(world_size=2, timeout=60.0):
    """Spawn CPU processes; run one fsdp_adam_step over MultiProcessGroup.

    Deterministic data (seed 79): params [(5,), (2,3)], per-rank grads = base + noise.
    Each rank returns the all-gathered full (padded-trimmed by caller) new params plus
    its local m/v shard and metadata.
    """
    import multiprocessing as mp
    world_size = int(world_size)
    if world_size < 1:
        raise ValueError("world_size 必须 >= 1")
    rng = np.random.default_rng(79)
    shapes = [(5,), (2, 3)]
    params = [rng.normal(0, .5, s).astype(np.float32) for s in shapes]
    base = [rng.normal(0, .5, s).astype(np.float32) for s in shapes]
    gs = [[base[i] + rng.normal(0, .1, s).astype(np.float32) for i, s in enumerate(shapes)]
          for _ in range(world_size)]
    data = (params, shapes, gs)
    ctx = mp.get_context("spawn")
    queues = [ctx.Queue() for _ in range(world_size)]
    barrier = ctx.Barrier(world_size)
    out_q = ctx.Queue()
    ps = [ctx.Process(target=_mp_fsdp_worker,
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
        raise RuntimeError("FSDP multiprocess selftest 超时（%ss）" % timeout)
    out = {}
    for _ in range(world_size):
        try:
            r, v = out_q.get(timeout=5)
        except Exception as exc:                     # noqa: BLE001
            raise RuntimeError("FSDP multiprocess selftest 未收到结果: %r；exitcodes=%s"
                               % (exc, [p.exitcode for p in ps]))
        out[int(r)] = v
    return [out[r] for r in range(world_size)]
