# -*- coding: utf-8 -*-
"""M4 / R103: expert-parallel (EP) MoE reference — expert sharding, top-k gate routing,
all-reduce combine, ORV autograd same-math vs dense MoE.

Toy MoE layer (single token batch, top-k gate):

    logits = x @ Wg^T                # [N, E]  (gate replicated on all ranks)
    vals, idx = topk(logits, k)      # [N, k]
    w = softmax(vals, dim=-1)        # [N, k]  (re-normalised over the k chosen experts)

    out = Σ_{e} Σ_{tokens routed to e}  w[n, slot] * Expert_e(x[n])

Expert-parallel: E experts are split across `world` ranks (contiguous blocks);
each rank owns only its local experts' parameters and computes its **partial**
output.  Real EP all-reduces the partial outputs (sum) → full MoE output.
Backward: each rank backprops `dL/d(partial_r) = G` (for a linear probe loss
`Σ out·G`), then all-reduces dX and dWg across ranks (replicated inputs), while
expert gradients stay local (each expert lives on one rank).

Scope: single 2-D token batch, top-k softmax gate, 2-layer tanh experts, CPU
host reference + ORV autograd.  No token all-to-all / capacity factor / drop /
load balancing loss; not a distributed GPU implementation.
"""
import numpy as np

__all__ = ["ep_expert_range", "ep_init_params", "ep_local_partial",
           "ep_dense_reference_torch", "run_ep_same_math_selftest",
           "run_multiprocess_ep_selftest"]

_EP_D, _EP_H, _EP_E, _EP_K, _EP_N = 8, 12, 4, 2, 6


def ep_expert_range(rank, world, n_experts):
    """Contiguous expert block owned by ``rank`` (requires n_experts % world == 0)."""
    rank, world, n_experts = int(rank), int(world), int(n_experts)
    if world < 1 or not (0 <= rank < world):
        raise ValueError("rank=%d world=%d 非法" % (rank, world)
                         + "。修法：0 <= rank < world 且 world >= 1")
    if n_experts % world != 0:
        raise ValueError("n_experts=%d 不能被 world=%d 整除" % (n_experts, world)
                         + "。修法：选能整除的 world，或把专家补齐到 world 的倍数")
    per = n_experts // world
    return list(range(rank * per, (rank + 1) * per))


def ep_init_params(seed=0, D=_EP_D, H=_EP_H, E=_EP_E):
    """Return (gate_w [E,D], experts[E][W1(H,D), b1(H), W2(D,H), b2(D)]) float32."""
    rng = np.random.default_rng(int(seed))
    wg = rng.normal(0, .4, (E, D)).astype(np.float32)
    experts = []
    for _ in range(E):
        experts.append([rng.normal(0, .4, (H, D)).astype(np.float32),
                        np.zeros(H, np.float32),
                        rng.normal(0, .4, (D, H)).astype(np.float32),
                        np.zeros(D, np.float32)])
    return wg, experts


def ep_local_partial(x, gate_w, experts, expert_ids, top_k=_EP_K):
    """ORV-autograd partial MoE output from this rank's local experts.

    x: Tensor [N, D]; gate_w: Tensor [E, D] (replicated, E = total experts);
    experts: dict global-expert-id -> [W1, b1, W2, b2] of Tensors (local only);
    expert_ids: iterable of global expert ids owned by this rank.
    Returns Tensor [N, D] = sum over local experts of routed weighted outputs.
    """
    import tgai_go.train as T
    N, D = int(x.shape[0]), int(x.shape[1])
    logits = x @ gate_w.T                          # [N, E]
    vals, idx = T.topk(logits, int(top_k), dim=-1)  # vals [N,K], idx int64 [N,K]
    w = T.softmax(vals, dim=-1)                    # [N,K]
    idx_np = np.asarray(idx.to_numpy(), np.int64)
    N, D = int(x.shape[0]), int(x.shape[1])
    tokens_all = np.repeat(np.arange(N, dtype=np.int64), int(top_k))
    idx_flat = idx_np.reshape(-1)
    w_flat = w.reshape(N * int(top_k))
    out = None
    for e in sorted(int(v) for v in expert_ids):
        pos = np.nonzero(idx_flat == e)[0]
        if pos.size == 0:
            continue
        tok = tokens_all[pos]
        x_e = x[tok]                               # gather rows (repeats allowed)
        W1, b1, W2, b2 = experts[e]
        h = T.functional.tanh(x_e @ W1.T + b1)
        y = h @ W2.T + b2
        yw = y * w_flat[pos].reshape(-1, 1)
        index2 = np.broadcast_to(tok[:, None], (int(tok.size), D)).astype(np.int64)
        contrib = T.scatter_add(T.tensor(np.zeros((N, D), np.float32)), 0, index2, yw)
        out = contrib if out is None else out + contrib
    if out is None:
        out = x * 0.0
    return out


def ep_dense_reference_torch(x, wg, experts, G, top_k=_EP_K):
    """Independent torch dense MoE oracle (all experts, index_add combine)."""
    import torch
    x = np.asarray(x, np.float32)
    wg = np.asarray(wg, np.float32)
    G = np.asarray(G, np.float32)
    N, D = x.shape
    xt = torch.tensor(x.copy(), requires_grad=True)
    wgt = torch.tensor(wg.copy(), requires_grad=True)
    et = [[torch.tensor(np.asarray(p, np.float32).copy(), requires_grad=True) for p in ex]
          for ex in experts]
    logits = xt @ wgt.T
    vals, idx = torch.topk(logits, int(top_k), dim=-1)
    w = torch.softmax(vals, dim=-1)
    out = torch.zeros(N, D)
    for e in range(len(et)):
        sel = (idx == e)
        tok, kk = sel.nonzero(as_tuple=True)
        if tok.numel() == 0:
            continue
        W1, b1, W2, b2 = et[e]
        h = torch.tanh(xt[tok] @ W1.T + b1)
        y = h @ W2.T + b2
        out = out + torch.index_add(torch.zeros(N, D), 0, tok,
                                    y * w[tok, kk][:, None])
    loss = (out * torch.tensor(G)).sum()
    loss.backward()
    return {"out": out.detach().numpy(), "dx": xt.grad.numpy(),
            "dwg": wgt.grad.numpy(),
            "expert_grads": [[p.grad.numpy() for p in ex] for ex in et],
            "loss": float(loss.detach())}


def _rel(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    return float(np.abs(a - b).max() / max(1e-9, float(np.abs(b).max())))


def _ep_data(seed=0):
    rng = np.random.default_rng(int(seed))
    x = rng.normal(0, 1, (_EP_N, _EP_D)).astype(np.float32)
    G = rng.normal(0, .5, (_EP_N, _EP_D)).astype(np.float32)
    wg, experts = ep_init_params(seed=seed)
    return x, G, wg, experts


def run_ep_same_math_selftest(world=2, top_k=_EP_K, seed=0):
    """Single-process EP simulation (rank partials summed) vs torch dense MoE."""
    import tgai_go.train as T
    x, G, wg, experts = _ep_data(seed)
    xt = T.tensor(x.copy(), requires_grad=True)
    wgt = T.tensor(wg.copy(), requires_grad=True)
    et = {e: [T.tensor(np.asarray(p, np.float32).copy(), requires_grad=True)
              for p in experts[e]] for e in range(len(experts))}
    world = int(world)
    ranks = [ep_expert_range(r, world, len(experts)) for r in range(world)]
    partials = [ep_local_partial(xt, wgt, et, ids, top_k=top_k) for ids in ranks]
    out = partials[0]
    for p in partials[1:]:
        out = out + p
    loss = (out * T.tensor(G)).sum()
    loss.backward()

    ref = ep_dense_reference_torch(x, wg, experts, G, top_k=top_k)
    ex_grad_rel = 0.0
    for e in range(len(experts)):
        for i in range(4):
            ex_grad_rel = max(ex_grad_rel,
                              _rel(et[e][i].grad, ref["expert_grads"][e][i]))
    return {"world": world, "top_k": int(top_k),
            "out_rel": _rel(out.to_numpy(), ref["out"]),
            "dx_rel": _rel(xt.grad, ref["dx"]),
            "dwg_rel": _rel(wgt.grad, ref["dwg"]),
            "expert_grad_rel": ex_grad_rel,
            "loss_rel": abs(float(loss.to_numpy()) - ref["loss"]) / max(1e-9, abs(ref["loss"])),
            "rank_experts": ranks}


def _mp_ep_worker(rank, world, queues, barrier, out_q, data):
    try:
        import os
        import tgai_go.train as T
        from .process_group import MultiProcessGroup
        gp = MultiProcessGroup(rank, world, queues, barrier)
        x, G, wg, experts = data["x"], data["G"], data["wg"], data["experts"]
        top_k = int(data["top_k"])
        E = len(experts)
        ids = ep_expert_range(rank, world, E)
        xt = T.tensor(x.copy(), requires_grad=True)
        wgt = T.tensor(wg.copy(), requires_grad=True)
        et = {e: [T.tensor(np.asarray(p, np.float32).copy(), requires_grad=True)
                  for p in experts[e]] for e in ids}
        partial = ep_local_partial(xt, wgt, et, ids, top_k=top_k)
        full_out = np.asarray(gp.all_reduce(partial.to_numpy(), op="sum"), np.float32)
        loss = float(np.sum(full_out * G))
        # dL/d(partial_rank) = G (linear probe loss); backprop local part only
        (partial * T.tensor(G)).sum().backward()
        dx = np.asarray(gp.all_reduce(xt.grad, op="sum"), np.float32)
        dwg = np.asarray(gp.all_reduce(wgt.grad, op="sum"), np.float32)
        local_grads = {str(e): [np.asarray(p.grad, np.float32).tolist() for p in et[e]]
                       for e in ids}
        gp.barrier()
        out_q.put((rank, {"ok": True, "pid": os.getpid(), "ids": ids,
                          "out": full_out.tolist(), "loss": loss,
                          "dx": dx.tolist(), "dwg": dwg.tolist(),
                          "local_grads": local_grads}))
    except BaseException as exc:                     # noqa: BLE001
        out_q.put((rank, {"ok": False, "err": "%s: %s" % (type(exc).__name__, str(exc)[:200])}))


def run_multiprocess_ep_selftest(world=2, top_k=_EP_K, seed=0, timeout=120.0):
    """2-process CPU expert-parallel MoE step vs torch dense oracle."""
    import multiprocessing as mp
    import time
    world = int(world)
    x, G, wg, experts = _ep_data(seed)
    data = {"x": x, "G": G, "wg": wg, "experts": experts, "top_k": int(top_k)}
    ctx = mp.get_context("spawn")
    queues = [ctx.Queue() for _ in range(world)]
    barrier = ctx.Barrier(world)
    out_q = ctx.Queue()
    ps = [ctx.Process(target=_mp_ep_worker,
                      args=(r, world, queues, barrier, out_q, data))
          for r in range(world)]
    for p in ps:
        p.start()
    out = {}
    deadline = time.time() + float(timeout)
    while len(out) < world and time.time() < deadline:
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
        raise RuntimeError("EP autograd selftest 超时（%ss）" % timeout)
    missing = [r for r in range(world) if r not in out]
    if missing:
        raise RuntimeError("EP autograd selftest 未收到结果: missing=%r；exitcodes=%s"
                           % (missing, [p.exitcode for p in ps]))
    if not all(out[r].get("ok") for r in range(world)):
        raise RuntimeError("EP autograd worker 失败: %r"
                           % [out[r].get("err") for r in range(world)])
    ref = ep_dense_reference_torch(x, wg, experts, G, top_k=top_k)
    rr = [out[r] for r in range(world)]
    out_rel = max(_rel(np.asarray(r["out"], np.float32), ref["out"]) for r in rr)
    dx_rel = max(_rel(np.asarray(r["dx"], np.float32), ref["dx"]) for r in rr)
    dwg_rel = max(_rel(np.asarray(r["dwg"], np.float32), ref["dwg"]) for r in rr)
    ex_grad_rel = 0.0
    for r in rr:
        for e_s, gs in r["local_grads"].items():
            e = int(e_s)
            for i in range(4):
                ex_grad_rel = max(ex_grad_rel,
                                  _rel(np.asarray(gs[i], np.float32), ref["expert_grads"][e][i]))
    loss_rel = max(abs(float(r["loss"]) - ref["loss"]) / max(1e-9, abs(ref["loss"])) for r in rr)
    return {"world": world, "top_k": int(top_k),
            "rank_results": rr,
            "out_rel": out_rel, "dx_rel": dx_rel, "dwg_rel": dwg_rel,
            "expert_grad_rel": ex_grad_rel, "loss_rel": loss_rel,
            "rank_experts": [r["ids"] for r in rr]}
