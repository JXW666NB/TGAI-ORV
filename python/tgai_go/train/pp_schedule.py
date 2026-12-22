# -*- coding: utf-8 -*-
"""M4 / R100: pipeline-parallel schedule reference + ORV-autograd same-math test.

Scope: **single-process protocol/schedule reference** (no multi-process p2p).
Stages are simulated as functions; activation / gradient messages between stages
are plain numpy arrays and each stage boundary is a detached leaf tensor, so
every stage owns its own autograd graph (this is the PP contract: no cross-stage
autograd, only activation forward / gradient backward messages).

What is validated:
  * ``gpipe`` schedule: all forwards, then all backwards.
  * ``1f1b`` schedule: warmup forwards then alternating forward/backward.
  * dependency validity (DAG) and in-flight microbatch bound (1F1B: <= num_stages).
  * pipeline training accumulates EXACTLY the same gradients / AdamW steps as a
    single full-batch backward (same init / data / optimizer).
"""
from collections import deque

import numpy as np

__all__ = ["pp_stage_sequences", "make_pp_schedule", "validate_pp_schedule",
           "run_pp_same_math_selftest"]


def pp_stage_sequences(num_stages, num_microbatches, policy="1f1b"):
    """Return per-stage event sequences: seqs[s] = [("F"|"B", microbatch), ...].

    Numbers are in the canonical Megatron order:
      gpipe: F*M then B*M (reversed order for B within a stage is not required;
             global ordering comes from the DAG, each stage just does F's then B's).
      1f1b:  warmup = min(M, P-1-s) forwards, then (F,B) pairs, then cooldown B's.
    """
    P, M = int(num_stages), int(num_microbatches)
    if P < 1 or M < 1:
        raise ValueError("num_stages / num_microbatches 必须 >= 1")
    if policy == "gpipe":
        return [[("F", m) for m in range(M)] + [("B", m) for m in range(M)]
                for _ in range(P)]
    if policy == "1f1b":
        seqs = []
        for s in range(P):
            W = min(M, P - 1 - s)
            seq = [("F", m) for m in range(W)]
            for i in range(M - W):
                if W + i < M:
                    seq.append(("F", W + i))
                seq.append(("B", i))
            for i in range(M - W, M):
                seq.append(("B", i))
            seqs.append(seq)
        return seqs
    raise ValueError("未知 PP schedule policy=%r（支持 'gpipe' / '1f1b'）" % (policy,))


def validate_pp_schedule(seqs, num_stages, num_microbatches):
    """Validate a per-stage schedule and return a topological global order.

    Edges: per-stage sequence order; F(s,m) -> F(s+1,m); B(s+1,m) -> B(s,m);
    F(s,m) -> B(s,m).  Raises ValueError on duplicates / missing events / cycles.
    Returns dict(order, max_inflight, max_inflight_overall).
    """
    P, M = int(num_stages), int(num_microbatches)
    expected = {(op, s, m) for s in range(P) for m in range(M) for op in ("F", "B")}
    seen, nodes = 0, set()
    for s in range(P):
        for ev in seqs[s]:
            if len(ev) != 2 or ev[0] not in ("F", "B") or not (0 <= int(ev[1]) < M):
                raise ValueError("非法事件 %r (stage %d)" % (ev, s))
            n = (ev[0], s, int(ev[1]))
            if n in nodes:
                raise ValueError("重复事件 %r" % (n,))
            nodes.add(n); seen += 1
    if nodes != expected:
        raise ValueError("schedule 缺事件: 期望 %d 个, 得到 %d 个" % (len(expected), seen))

    edges = {n: [] for n in nodes}
    indeg = {n: 0 for n in nodes}

    def add(a, b):
        edges[a].append(b); indeg[b] += 1

    for s in range(P):
        seq = seqs[s]
        for i in range(len(seq) - 1):
            add((seq[i][0], s, int(seq[i][1])), (seq[i + 1][0], s, int(seq[i + 1][1])))
    for s in range(P - 1):
        for m in range(M):
            add(("F", s, m), ("F", s + 1, m))
            add(("B", s + 1, m), ("B", s, m))
    for s in range(P):
        for m in range(M):
            add(("F", s, m), ("B", s, m))

    # deterministic Kahn topo sort
    def key(n):
        return (0 if n[0] == "F" else 1, n[1], n[2])
    q = deque(sorted([n for n in nodes if indeg[n] == 0], key=key))
    order = []
    while q:
        n = q.popleft(); order.append(n)
        for v in edges[n]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(order) != len(nodes):
        raise ValueError("schedule 依赖有环（1F1B/GPipe 顺序不成立）")

    cur = [0] * P; mx = [0] * P
    for op, s, _m in order:
        cur[s] += 1 if op == "F" else -1
        if cur[s] < 0:
            raise ValueError("stage %d 的 backward 先于 forward（in-flight < 0）" % s)
        mx[s] = max(mx[s], cur[s])
    return {"order": order, "max_inflight": mx,
            "max_inflight_overall": max(mx) if P else 0}


def make_pp_schedule(num_stages, num_microbatches, policy="1f1b"):
    """Build + validate a pipeline schedule; returns dict with events and metrics."""
    P, M = int(num_stages), int(num_microbatches)
    seqs = pp_stage_sequences(P, M, policy)
    v = validate_pp_schedule(seqs, P, M)
    return {"policy": policy, "num_stages": P, "num_microbatches": M,
            "stage_sequences": seqs, "order": v["order"],
            "max_inflight": v["max_inflight"],
            "max_inflight_overall": v["max_inflight_overall"]}


# ===========================================================================
# ORV-autograd same-math test: 3-stage tanh MLP, microbatches, detached boundaries
# ===========================================================================

_PP_D, _PP_H, _PP_O = 8, 16, 4
_PP_BATCH = 8


def _pp_init(seed=0):
    """6 params for a 3-stage MLP: [W1(H,D), b1(H), W2(H,H), b2(H), W3(O,H), b3(O)]."""
    rng = np.random.default_rng(int(seed))
    return [rng.normal(0, .4, (_PP_H, _PP_D)).astype(np.float32),
            np.zeros(_PP_H, np.float32),
            rng.normal(0, .4, (_PP_H, _PP_H)).astype(np.float32),
            np.zeros(_PP_H, np.float32),
            rng.normal(0, .4, (_PP_O, _PP_H)).astype(np.float32),
            np.zeros(_PP_O, np.float32)]


def _pp_batches(num_microbatches, seed=13):
    rng = np.random.default_rng(int(seed))
    x = rng.normal(0, 1, (_PP_BATCH, _PP_D)).astype(np.float32)
    y = rng.normal(0, 1, (_PP_BATCH, _PP_O)).astype(np.float32)
    M = int(num_microbatches)
    if _PP_BATCH % M:
        raise ValueError("_PP_BATCH 必须能被 num_microbatches 整除")
    n = _PP_BATCH // M
    return [(x[i * n:(i + 1) * n].copy(), y[i * n:(i + 1) * n].copy()) for i in range(M)], x, y


def _pp_stage_forward(stage, wb, x):
    """3-stage toy: stage0/1 tanh linear, stage2 linear."""
    import tgai_go.train as T
    W, b = wb
    z = x @ W.T + b
    if stage < 2:
        return T.functional.tanh(z)
    return z


def _pp_new_tensors(init):
    import tgai_go.train as T
    return [[T.tensor(np.asarray(init[2 * s], np.float32).copy(), requires_grad=True),
             T.tensor(np.asarray(init[2 * s + 1], np.float32).copy(), requires_grad=True)]
            for s in range(3)]


def _pp_run(params, batches, schedule):
    """Run one pipeline step (forward+backward events) on ORV autograd.

    ``params``: 3 x [W, b] ORV leaf tensors (reused across steps, like a normal
    training loop).  Gradients are accumulated into the leaves' .grad across
    microbatches.
    Returns (flat param tensors, per-microbatch losses).  Gradients are
    accumulated into the leaf params' .grad across microbatches.
    """
    import tgai_go.train as T
    P = int(schedule["num_stages"])
    M = int(schedule["num_microbatches"])
    for st in params:
        for p in st:
            p.grad = None
    act = {}     # (stage, mb) -> (input leaf, output tensor)
    gmsg = {}    # (stage, mb) -> numpy grad wrt that stage's output (from stage+1)
    losses = {}
    for op, s, m in schedule["order"]:
        if op == "F":
            if s == 0:
                xin = batches[m][0].copy()
            else:
                xin = np.asarray(act[(s - 1, m)][1].data, np.float32).copy()
            inp = T.tensor(xin, requires_grad=True)     # detached stage-boundary leaf
            out = _pp_stage_forward(s, params[s], inp)
            act[(s, m)] = (inp, out)
        else:
            inp, out = act[(s, m)]
            if s == P - 1:
                y_np = batches[m][1]
                d = out - T.tensor(y_np)
                raw = (d * d).mean()
                losses[m] = float(np.asarray(raw.to_numpy(), np.float32).reshape(-1)[0])
                # sum over microbatches of raw.mean() would be M * full-batch mean
                # (each microbatch is B/M rows); scale by 1/M so the accumulated
                # gradient equals the full-batch mean gradient.
                loss = raw * (1.0 / M)
                loss.backward()
            else:
                g = gmsg[(s, m)]
                (out * T.tensor(g)).sum().backward()
            if s > 0:
                gmsg[(s - 1, m)] = np.asarray(inp.grad, np.float32).copy()
            # free the activation record once its backward is done (memory release)
            del act[(s, m)]
    flat = [p for st in params for p in st]
    return flat, losses


def _pp_baseline(init, x, y, lr, steps):
    """Single full-batch (non-pipelined) ORV autograd + AdamW, same init/data."""
    import tgai_go.train as T
    flat = [T.tensor(np.asarray(a, np.float32).copy(), requires_grad=True) for a in init]
    opt = T.optim.AdamW(flat, lr=float(lr), betas=(0.9, 0.95), weight_decay=0.0)
    xt = T.tensor(x.copy()); yt = T.tensor(y.copy())
    losses = []
    w1, b1, w2, b2, w3, b3 = flat
    for _ in range(int(steps)):
        for p in flat:
            p.grad = None
        h = T.functional.tanh(xt @ w1.T + b1)
        h2 = T.functional.tanh(h @ w2.T + b2)
        out = h2 @ w3.T + b3
        d = out - yt
        loss = (d * d).mean()
        loss.backward()
        losses.append(float(np.asarray(loss.to_numpy(), np.float32).reshape(-1)[0]))
        opt.step()
    return [np.asarray(p.data, np.float32).copy() for p in flat], losses


def _rel(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    return float(np.abs(a - b).max() / max(1e-9, float(np.abs(b).max())))


def run_pp_same_math_selftest(num_stages=3, num_microbatches=4, policy="1f1b",
                              steps=2, lr=0.01, seed=0):
    """End-to-end PP same-math check for one schedule (single process, CPU).

    Returns dict: schedule metrics, grad_rel, loss_rel, param_rel, per-step losses.
    """
    import tgai_go.train as T
    P, M = int(num_stages), int(num_microbatches)
    if P != 3:
        raise ValueError("toy 模型固定 3 个 stage（got %d）" % P)
    batches, x, y = _pp_batches(M)
    sched = make_pp_schedule(P, M, policy)
    init = _pp_init(seed)
    pp_losses = []
    grad_rel = None
    # ---- PP steps: persistent ORV leaf tensors + persistent AdamW state ----
    params = _pp_new_tensors(init)
    flat = [p for st in params for p in st]
    opt = T.optim.AdamW(flat, lr=float(lr), betas=(0.9, 0.95), weight_decay=0.0)
    for step in range(int(steps)):
        flat, losses = _pp_run(params, batches, sched)
        mloss = float(np.mean([losses[m] for m in range(M)]))
        pp_losses.append(mloss)
        if step == 0:
            grads = [None if p.grad is None else np.asarray(p.grad, np.float32).copy()
                     for p in flat]
            # gradient parity vs full-batch backward at the initial point
            base_flat = [T.tensor(np.asarray(a, np.float32).copy(), requires_grad=True)
                         for a in init]
            w1, b1, w2, b2, w3, b3 = base_flat
            xt = T.tensor(x.copy()); yt = T.tensor(y.copy())
            h = T.functional.tanh(xt @ w1.T + b1)
            h2 = T.functional.tanh(h @ w2.T + b2)
            out = h2 @ w3.T + b3
            loss = ((out - yt) ** 2).mean()
            loss.backward()
            bgrad = [np.asarray(p.grad, np.float32) for p in base_flat]
            grad_rel = max(_rel(g, b) for g, b in zip(grads, bgrad))
        opt.step()
    pp_now = [np.asarray(p.data, np.float32).copy() for p in flat]
    # ---- baseline (same lr, AdamW over 6 params, same init) ----
    base_params, base_losses = _pp_baseline(init, x, y, lr, steps)
    loss_rel = float(np.abs(np.asarray(pp_losses) - np.asarray(base_losses)).max()
                     / max(1e-9, float(np.abs(base_losses).max())))
    param_rel = max(_rel(a, b) for a, b in zip(pp_now, base_params))
    return {"policy": policy, "num_stages": P, "num_microbatches": M,
            "steps": int(steps), "lr": float(lr),
            "max_inflight": sched["max_inflight"],
            "max_inflight_overall": sched["max_inflight_overall"],
            "n_events": len(sched["order"]),
            "grad_rel": grad_rel, "loss_rel": loss_rel, "param_rel": param_rel,
            "pp_losses": pp_losses, "base_losses": base_losses}
