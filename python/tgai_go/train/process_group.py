# -*- coding: utf-8 -*-
"""Backend-agnostic ProcessGroup protocol (M4 seed) — R61.

This is the common collective surface intended for FSDP/ZeRO, tensor/pipeline
parallel and expert parallel.  It is deliberately *not* yet wired into the
existing ``dist.DataParallel`` host/NCCL backend: that remains the verified DP
path.  Two reference implementations live here:

* ``ProcessGroup``      -- abstract interface (rank/world_size + collectives).
* ``ThreadedProcessGroup`` -- in-process multi-thread reference used for
  protocol/algebra tests (2+ ranks, real barrier).  It validates collective
  ordering/math but does NOT exercise sockets/GPC/NCCL or multi-process memory;
  a real multi-process / multi-GPU backend must implement the same interface
  and pass these tests before being claimed.
* ``MultiProcessGroup`` -- spawned CPU processes over multiprocessing queues.
* ``GlooProcessGroup``  -- R249: adapter over ``torch.distributed`` gloo
  (real socket collectives, CPU).  Presence/availability is probed lazily; it is
  used as a third-party protocol conformance check, NOT as the training backend.
  Multi-GPU NCCL remains a separate, unverified path.

Collective semantics (numpy arrays, float32/float64/int supported):
  all_reduce(arr, op="sum"|"mean")      -> reduced array (same shape)
  all_gather(arr)                       -> list of per-rank arrays (rank order)
  reduce_scatter(arr, op="sum"|"mean")  -> flat arr is split into world_size
                                            equal chunks; each rank returns the
                                            reduction of its chunk across ranks
  broadcast(arr, src=0)                 -> src's array (same shape all ranks)
  barrier()                             -> blocks until all ranks arrive
"""
import multiprocessing as mp
import os
import shutil
import tempfile
import threading
from datetime import timedelta

import numpy as np

__all__ = ["ProcessGroup", "ThreadedProcessGroup", "MultiProcessGroup",
           "GlooProcessGroup", "run_multiprocess_selftest",
           "run_multiprocess_gloo_selftest", "torch_distributed_status"]


class ProcessGroup(object):
    """Abstract collective interface; ranks are 0..world_size-1."""

    def __init__(self, rank, world_size):
        self.rank = int(rank)
        self.world_size = int(world_size)
        if self.world_size < 1:
            raise ValueError("ProcessGroup world_size 必须 >= 1，收到 %r" % (world_size,))
        if not (0 <= self.rank < self.world_size):
            raise ValueError("ProcessGroup rank=%d 超出 [0,%d)"
                             % (self.rank, self.world_size))

    def all_reduce(self, arr, op="sum"):
        raise NotImplementedError

    def all_gather(self, arr):
        raise NotImplementedError

    def reduce_scatter(self, arr, op="sum"):
        raise NotImplementedError

    def broadcast(self, arr, src=0):
        raise NotImplementedError

    def barrier(self):
        raise NotImplementedError

    def __repr__(self):
        return "%s(rank=%d, world_size=%d)" % (type(self).__name__, self.rank, self.world_size)


class _ThreadedState(object):
    def __init__(self, world_size):
        self.world_size = int(world_size)
        self.barrier = threading.Barrier(self.world_size)
        self.slots = [None] * self.world_size


def _check_op(op):
    if op not in ("sum", "mean"):
        raise ValueError("collective op 只支持 'sum'/'mean'，收到 %r" % (op,))
    return op


def _reduce(parts, op):
    parts = [np.asarray(p) for p in parts]
    shape = parts[0].shape
    dtype = parts[0].dtype
    for p in parts[1:]:
        if p.shape != shape:
            raise ValueError("collective 输入形状不一致: %s vs %s" % (shape, p.shape))
    if op == "sum":
        out = np.zeros(shape, dtype=dtype)
        for p in parts:
            out = out + p.astype(dtype, copy=False)
        return out
    # mean: avoid int truncation surprises by requiring floating for mean
    if dtype.kind not in "fc":
        raise ValueError("all_reduce mean 需要浮点数组，收到 dtype=%s" % dtype)
    return _reduce(parts, "sum") / dtype.type(len(parts))


class ThreadedProcessGroup(ProcessGroup):
    """In-process threaded reference group (for protocol tests; not a real network backend).

    All ranks must be constructed with the same ``state`` returned by
    ``ThreadedProcessGroup.new_state(world_size)`` and call collectives in the
    same order (standard collective contract).
    """

    def __init__(self, rank, world_size, state):
        ProcessGroup.__init__(self, rank, world_size)
        if not isinstance(state, _ThreadedState) or state.world_size != self.world_size:
            raise ValueError("ThreadedProcessGroup 需要与 world_size 匹配的共享 state")
        self._state = state

    @staticmethod
    def new_state(world_size):
        return _ThreadedState(world_size)

    def _exchange(self, obj):
        self._state.slots[self.rank] = obj
        self._state.barrier.wait()
        got = list(self._state.slots)
        # 第二次 barrier：确保所有 rank 都复制完 slots 后再进入下一轮 collective
        # （否则连续 collective 时，快线程会覆盖慢线程尚未读的 slot）。
        self._state.barrier.wait()
        return got

    def barrier(self):
        self._state.barrier.wait()

    def all_reduce(self, arr, op="sum"):
        _check_op(op)
        arr = np.asarray(arr)
        if self.world_size == 1:
            return arr.copy()
        parts = self._exchange(arr.copy())
        return _reduce(parts, op)

    def all_gather(self, arr):
        arr = np.asarray(arr)
        if self.world_size == 1:
            return [arr.copy()]
        return [np.asarray(p).copy() for p in self._exchange(arr.copy())]

    def reduce_scatter(self, arr, op="sum"):
        _check_op(op)
        arr = np.asarray(arr)
        if self.world_size == 1:
            return arr.copy()
        if arr.shape[0] % self.world_size != 0:
            raise ValueError("reduce_scatter 需要第 0 维可被 world_size=%d 整除，收到 %s"
                             % (self.world_size, arr.shape))
        parts = self._exchange(arr.copy())
        chunk = arr.shape[0] // self.world_size
        sl = slice(self.rank * chunk, (self.rank + 1) * chunk)
        return _reduce([p[sl] for p in parts], op)

    def broadcast(self, arr, src=0):
        if not (0 <= int(src) < self.world_size):
            raise ValueError("broadcast src=%r 超出 [0,%d)" % (src, self.world_size))
        arr = np.asarray(arr)
        if self.world_size == 1:
            return arr.copy()
        parts = self._exchange(arr.copy())
        return np.asarray(parts[int(src)]).copy()


class MultiProcessGroup(ProcessGroup):
    """Real multi-process CPU reference group (spawn, multiprocessing queues + barrier).

    Each rank runs in its own OS process; small numpy arrays are pickled through
    per-rank queues (every rank sends its object to every queue).  This validates
    collective ordering/math across processes; it is **not** a GPU/NCCL backend
    and copies via host memory.  Collective contract is the same as
    ``ThreadedProcessGroup``.  Queues/barrier are supplied by the caller (see
    ``run_multiprocess_selftest``).
    """

    def __init__(self, rank, world_size, queues, barrier, timeout=30.0):
        ProcessGroup.__init__(self, rank, world_size)
        if len(queues) != self.world_size:
            raise ValueError("MultiProcessGroup 需要 world_size 个队列")
        self._queues = queues
        self._barrier = barrier
        self._timeout = float(timeout)

    def barrier(self):
        self._barrier.wait(timeout=self._timeout)

    def _exchange(self, obj):
        for q in self._queues:
            q.put((self.rank, obj))
        self._barrier.wait(timeout=self._timeout)
        mine = self._queues[self.rank]
        got = [mine.get(timeout=self._timeout) for _ in range(self.world_size)]
        got.sort(key=lambda kv: kv[0])
        self._barrier.wait(timeout=self._timeout)
        return [v for _, v in got]

    def all_reduce(self, arr, op="sum"):
        _check_op(op)
        arr = np.asarray(arr)
        if self.world_size == 1:
            return arr.copy()
        return _reduce(self._exchange(arr.copy()), op)

    def all_gather(self, arr):
        arr = np.asarray(arr)
        if self.world_size == 1:
            return [arr.copy()]
        return [np.asarray(p).copy() for p in self._exchange(arr.copy())]

    def reduce_scatter(self, arr, op="sum"):
        _check_op(op)
        arr = np.asarray(arr)
        if self.world_size == 1:
            return arr.copy()
        if arr.shape[0] % self.world_size != 0:
            raise ValueError("reduce_scatter 需要第 0 维可被 world_size=%d 整除，收到 %s"
                             % (self.world_size, arr.shape))
        parts = self._exchange(arr.copy())
        chunk = arr.shape[0] // self.world_size
        sl = slice(self.rank * chunk, (self.rank + 1) * chunk)
        return _reduce([p[sl] for p in parts], op)

    def broadcast(self, arr, src=0):
        if not (0 <= int(src) < self.world_size):
            raise ValueError("broadcast src=%r 超出 [0,%d)" % (src, self.world_size))
        arr = np.asarray(arr)
        if self.world_size == 1:
            return arr.copy()
        return np.asarray(self._exchange(arr.copy())[int(src)]).copy()


def _mp_selftest_worker(rank, world, queues, barrier, out_q):
    try:
        g = MultiProcessGroup(rank, world, queues, barrier)
        res = {}
        res["sum"] = g.all_reduce(np.full((2, 2), rank + 1, np.float32), "sum").tolist()
        res["mean"] = g.all_reduce(np.full((2, 2), rank + 1, np.float32), "mean").tolist()
        res["gather"] = [x.tolist() for x in
                         g.all_gather(np.array([rank, rank + 10], np.int64))]
        res["bcast"] = g.broadcast(np.array([rank, -1.0], np.float32), src=1).tolist()
        rs_in = np.arange(world * 2 * 2, dtype=np.float32).reshape(world * 2, 2) + rank
        res["rs"] = g.reduce_scatter(rs_in, "sum").tolist()
        g.barrier()
        res["ok"] = True
        out_q.put((rank, res))
    except BaseException as exc:                     # noqa: BLE001
        out_q.put((rank, {"ok": False, "err": "%s: %s" % (type(exc).__name__, str(exc)[:200])}))


def run_multiprocess_selftest(world_size=2, timeout=60.0):
    """Spawn `world_size` CPU processes and run the collective self-test.

    Returns a rank-ordered list of dicts (sum/mean/gather/bcast/rs/ok).  Raises
    RuntimeError on child timeout/crash; terminates children on timeout.
    """
    world_size = int(world_size)
    if world_size < 1:
        raise ValueError("world_size 必须 >= 1")
    ctx = mp.get_context("spawn")
    queues = [ctx.Queue() for _ in range(world_size)]
    barrier = ctx.Barrier(world_size)
    out_q = ctx.Queue()
    ps = [ctx.Process(target=_mp_selftest_worker,
                      args=(r, world_size, queues, barrier, out_q)) for r in range(world_size)]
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
        raise RuntimeError("MultiProcessGroup selftest 超时（%ss），已终止子进程" % timeout)
    out = {}
    for _ in range(world_size):
        try:
            r, v = out_q.get(timeout=5)
        except Exception as exc:                     # noqa: BLE001
            raise RuntimeError("MultiProcessGroup selftest 未收到结果: %r；exitcodes=%s"
                               % (exc, [p.exitcode for p in ps]))
        out[int(r)] = v
    return [out[r] for r in range(world_size)]


# ===========================================================================
# R249: real third-party collective backend (torch.distributed gloo, CPU)
# ===========================================================================

def torch_distributed_status():
    """Lazily probe ``torch.distributed`` (never imports torch at module import).

    Returns a JSON-friendly dict.  ``gloo`` / ``nccl`` only say whether the
    *backend* is compiled into torch; they do NOT claim that multi-GPU NCCL was
    verified (that needs >=2 GPUs and is reported separately by tools).
    """
    out = {"torch": None, "distributed": False, "gloo": False, "nccl": False,
           "cuda_available": False, "cuda_gpu_count": 0}
    try:
        import torch
        out["torch"] = str(torch.__version__)
        try:
            out["cuda_available"] = bool(torch.cuda.is_available())
            out["cuda_gpu_count"] = int(torch.cuda.device_count()) if out["cuda_available"] else 0
        except Exception:                                # noqa: BLE001
            pass
        try:
            import torch.distributed as dist
            out["distributed"] = bool(dist.is_available())
            if out["distributed"]:
                out["gloo"] = bool(dist.is_gloo_available())
                out["nccl"] = bool(dist.is_nccl_available())
        except Exception:                                # noqa: BLE001
            pass
    except Exception:                                    # noqa: BLE001
        pass
    return out


def _gloo_work_dtype(a):
    """gloo 不支持 fp16 集合通信 → 主机侧升 fp32 传输，返回后还原 dtype。"""
    return np.float32 if np.asarray(a).dtype == np.float16 else np.asarray(a).dtype


class GlooProcessGroup(ProcessGroup):
    """``ProcessGroup`` backed by ``torch.distributed`` gloo collectives (CPU).

    Requires an already-initialised gloo default process group in this process
    (``torch.distributed.init_process_group("gloo", ...)``).  Arrays are copied
    numpy <-> torch; collective ordering and the collective contract are the
    same as ``ThreadedProcessGroup`` / ``MultiProcessGroup``.  This is a
    protocol-conformance adapter over a real third-party backend, not a GPU
    training backend (no NCCL, no CUDA buffers, no multi-GPU claim).
    """

    def __init__(self, rank, world_size, group=None, timeout=60.0):
        ProcessGroup.__init__(self, rank, world_size)
        try:
            import torch
            import torch.distributed as dist
        except Exception as exc:                         # noqa: BLE001
            raise RuntimeError("GlooProcessGroup 需要 torch.distributed（torch 不可用: %r）。"
                               "修法：安装含 gloo 的 torch，或改用 ThreadedProcessGroup / "
                               "MultiProcessGroup" % (exc,))
        if not (dist.is_available() and dist.is_gloo_available()):
            raise RuntimeError("当前 torch 不支持 gloo 后端（torch.distributed.is_gloo_available()=False）。"
                               "修法：换用含 gloo 的 torch 构建，或改用 ThreadedProcessGroup / MultiProcessGroup")
        if not dist.is_initialized():
            raise RuntimeError("GlooProcessGroup 需要先调用 torch.distributed.init_process_group('gloo', ...)。"
                               "修法：在每个 rank 进程先 init_process_group(backend='gloo', ...) 再构造本对象")
        if int(dist.get_world_size(group)) != self.world_size:
            raise ValueError("GlooProcessGroup world_size=%d 与 torch.distributed 的 %d 不一致。"
                             "修法：让 init_process_group 的 world_size 与本对象一致"
                             % (self.world_size, int(dist.get_world_size(group))))
        if int(dist.get_rank(group)) != self.rank:
            raise ValueError("GlooProcessGroup rank=%d 与 torch.distributed 的 %d 不一致。"
                             "修法：让 init_process_group 的 rank 与本对象一致"
                             % (self.rank, int(dist.get_rank(group))))
        self._torch = torch
        self._dist = dist
        self._group = group
        self._timeout = float(timeout)

    def _to_torch(self, a):
        arr = np.ascontiguousarray(a, dtype=_gloo_work_dtype(a))
        return self._torch.from_numpy(arr.copy())

    def _from_torch(self, t, orig_dtype):
        return np.array(t.detach().cpu().numpy(), copy=True).astype(orig_dtype, copy=False)

    def all_reduce(self, arr, op="sum"):
        _check_op(op)
        a = np.asarray(arr)
        if self.world_size == 1:
            return a.copy()
        if op == "mean" and a.dtype.kind not in "fc":
            raise ValueError("all_reduce mean 需要浮点数组，收到 dtype=%s。修法：改用 op='sum' 或浮点数组" % a.dtype)
        t = self._to_torch(a)
        self._dist.all_reduce(t, op=self._dist.ReduceOp.SUM, group=self._group)
        out = self._from_torch(t, np.float32 if a.dtype == np.float16 else a.dtype)
        if op == "mean":
            out = out / np.dtype(out.dtype).type(self.world_size)
        return out.astype(a.dtype, copy=False)

    def all_gather(self, arr):
        a = np.asarray(arr)
        if self.world_size == 1:
            return [a.copy()]
        t = self._to_torch(a)
        outs = [self._torch.empty_like(t) for _ in range(self.world_size)]
        self._dist.all_gather(outs, t, group=self._group)
        return [self._from_torch(o, a.dtype) for o in outs]

    def reduce_scatter(self, arr, op="sum"):
        _check_op(op)
        a = np.asarray(arr)
        if self.world_size == 1:
            return a.copy()
        if a.shape[0] % self.world_size != 0:
            raise ValueError("reduce_scatter 需要第 0 维可被 world_size=%d 整除，收到 %s。"
                             "修法：把输入 pad 到 world_size 的整数倍"
                             % (self.world_size, a.shape))
        if op == "mean" and a.dtype.kind not in "fc":
            raise ValueError("reduce_scatter mean 需要浮点数组，收到 dtype=%s。修法：改用 op='sum' 或浮点数组" % a.dtype)
        chunk_rows = a.shape[0] // self.world_size
        chunk_shape = (chunk_rows,) + tuple(a.shape[1:])
        t = self._to_torch(a)
        flat = t.reshape(-1)
        out = self._torch.empty(flat.numel() // self.world_size, dtype=flat.dtype)
        fn = getattr(self._dist, "reduce_scatter_single", None)
        if fn is None:
            fn = getattr(self._dist, "reduce_scatter_tensor", None)
        if fn is not None:
            fn(out, flat, op=self._dist.ReduceOp.SUM, group=self._group)
        else:                                            # very old torch: correct fallback
            self._dist.all_reduce(flat, op=self._dist.ReduceOp.SUM, group=self._group)
            lo = self.rank * out.numel()
            out = flat[lo:lo + out.numel()].clone()
        res = self._from_torch(out, np.float32 if a.dtype == np.float16 else a.dtype)
        res = res.reshape(chunk_shape)
        if op == "mean":
            res = res / np.dtype(res.dtype).type(self.world_size)
        return res.astype(a.dtype, copy=False)

    def broadcast(self, arr, src=0):
        if not (0 <= int(src) < self.world_size):
            raise ValueError("broadcast src=%r 超出 [0,%d)。修法：传合法 rank（0 <= src < world_size）"
                             % (src, self.world_size))
        a = np.asarray(arr)
        if self.world_size == 1:
            return a.copy()
        t = self._to_torch(a)
        self._dist.broadcast(t, src=int(src), group=self._group)
        return self._from_torch(t, a.dtype)

    def barrier(self):
        self._dist.barrier(group=self._group)

    def destroy(self):
        """Destroy the underlying torch.distributed group (safe to call once)."""
        try:
            if self._dist.is_initialized():
                self._dist.destroy_process_group(self._group)
        except Exception:                                # noqa: BLE001
            pass


def _gloo_collective_checks(gp, rank, world):
    """Same payload/expectations as the MultiProcessGroup selftest."""
    res = {}
    res["sum"] = gp.all_reduce(np.full((2, 2), rank + 1, np.float32), "sum").tolist()
    res["mean"] = gp.all_reduce(np.full((2, 2), rank + 1, np.float32), "mean").tolist()
    res["gather"] = [x.tolist() for x in
                     gp.all_gather(np.array([rank, rank + 10], np.int64))]
    res["bcast"] = gp.broadcast(np.array([rank, -1.0], np.float32), src=1).tolist()
    rs_in = np.arange(world * 2 * 2, dtype=np.float32).reshape(world * 2, 2) + rank
    res["rs"] = gp.reduce_scatter(rs_in, "sum").tolist()
    return res


def _gloo_fsdp_checks(gp, rank, world):
    """One FSDP Adam step over gloo (same deterministic data as fsdp selftest seed 79)."""
    from .fsdp import flat_param_shard, fsdp_adam_step
    rng = np.random.default_rng(79)
    shapes = [(5,), (2, 3)]
    params = [rng.normal(0, .5, s).astype(np.float32) for s in shapes]
    base = [rng.normal(0, .5, s).astype(np.float32) for s in shapes]
    gs = [[base[i] + rng.normal(0, .1, s).astype(np.float32) for i, s in enumerate(shapes)]
          for _ in range(world)]
    shard = flat_param_shard(params, rank, world)
    ns, st = fsdp_adam_step(shard, shapes, gs[rank], 0.01, gp)
    full = np.concatenate([np.asarray(c, np.float32) for c in gp.all_gather(ns)])
    return {"fsdp_full": full.tolist(), "fsdp_shard_size": int(shard.size),
            "fsdp_m": st["m"].tolist(), "fsdp_v": st["v"].tolist(),
            "fsdp_step": int(st["step"]), "fsdp_chunk": int(st["chunk"]),
            "fsdp_total": int(st["total"])}


def _gloo_worker(rank, world, init_file, out_q, timeout, include_fsdp):
    import torch.distributed as dist
    try:
        dist.init_process_group(
            "gloo", init_method="file:///" + str(init_file).replace("\\", "/"),
            rank=int(rank), world_size=int(world),
            timeout=timedelta(seconds=float(timeout)))
        gp = GlooProcessGroup(rank, world, timeout=timeout)
        res = _gloo_collective_checks(gp, rank, world)
        if include_fsdp:
            res.update(_gloo_fsdp_checks(gp, rank, world))
        gp.barrier()
        res["ok"] = True
        res["backend"] = "gloo"
        res["pid"] = os.getpid()
        out_q.put((rank, res))
    except BaseException as exc:                         # noqa: BLE001
        out_q.put((rank, {"ok": False, "backend": "gloo", "pid": os.getpid(),
                          "err": "%s: %s" % (type(exc).__name__, str(exc)[:300])}))
    finally:
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:                                # noqa: BLE001
            pass


def run_multiprocess_gloo_selftest(world_size=2, timeout=90.0, include_fsdp=True):
    """Spawn CPU processes and run collectives + one FSDP Adam step over gloo.

    Returns a rank-ordered list of dicts (same keys as ``run_multiprocess_selftest``
    plus ``backend="gloo"``, ``pid`` and, when ``include_fsdp``, ``fsdp_*`` keys).
    Raises ``RuntimeError`` if torch.distributed/gloo is unavailable or a child
    times out/crashes.  This is a real multi-process third-party collective
    backend (gloo CPU sockets) — it does NOT exercise CUDA/NCCL.
    """
    world_size = int(world_size)
    if world_size < 1:
        raise ValueError("world_size 必须 >= 1。修法：传 >= 1 的整数")
    st = torch_distributed_status()
    if not st["gloo"]:
        raise RuntimeError("torch.distributed gloo 不可用（status=%r）；无法运行 Gloo selftest。"
                           "修法：安装含 gloo 的 torch，或改用 run_multiprocess_selftest" % (st,))
    tmpdir = tempfile.mkdtemp(prefix="orv_gloo_")
    init_file = os.path.join(tmpdir, "init")
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    ps = [ctx.Process(target=_gloo_worker,
                      args=(r, world_size, init_file, out_q, timeout, bool(include_fsdp)))
          for r in range(world_size)]
    try:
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
            raise RuntimeError("GlooProcessGroup selftest 超时（%ss），已终止子进程。"
                               "修法：增大 timeout 或检查子进程是否卡在集合通信" % timeout)
        out = {}
        for _ in range(world_size):
            try:
                r, v = out_q.get(timeout=5)
            except Exception as exc:                     # noqa: BLE001
                raise RuntimeError("GlooProcessGroup selftest 未收到结果: %r；exitcodes=%s。"
                                   "修法：查看子进程 stderr（多为 torch/gloo 初始化失败）"
                                   % (exc, [p.exitcode for p in ps]))
            out[int(r)] = v
        res = [out[r] for r in range(world_size)]
        bad = [v for v in res if not v.get("ok")]
        if bad:
            raise RuntimeError("GlooProcessGroup selftest 子进程失败: %r。修法：查看 err 字段定位" % (bad,))
        return res
    finally:
        try:
            shutil.rmtree(tmpdir, ignore_errors=True)
        except Exception:                                # noqa: BLE001
            pass
