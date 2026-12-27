#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""R232 实验 — ORV 原生音频前端 + CNN 分类器（合成 4 类音频），V100 上 ORV vs PyTorch 同初值/同数据对照。

管线：
  波形 [N,16000] (16kHz, 4 类: 低频音 / 高频音 / chirp / 带限噪声)
    → ORV `mel_spectrogram`（R228：n_fft=512, hop=160, n_mels=40, power=2）
    → ORV `power_to_db`（R231：top_db=80）
    → 标准化特征 [N,1,40,101]
    → CNN: Conv2d(1→8,k3,p1) → ReLU → AvgPool2d(2,2)（R230 切片快路径）
           → Conv2d(8→16,k3,p1) → ReLU → AdaptiveAvgPool2d((1,1))（R230 gather 计划）
           → Linear(16→4) → cross_entropy
  优化：AdamW(lr=1e-3, wd=1e-4)，batch=32。

ORV 与 PyTorch 使用**完全相同的初始权重**与**完全相同的特征/批次顺序**；比较 loss 轨迹、验证准确率、
每步耗时（含小模型主循环；这是实验对照，不是吞吐基准）。

用法（本地 CPU 或 V100）：
    python tools/exp_r232_audio_cnn.py --device cpu --steps 6 --train 64 --val 32
    python tools/exp_r232_audio_cnn.py --device cuda --steps 30 --train 320 --val 96 --json out.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

import tgai_go.train as T

try:
    import torch
    import torch.nn.functional as TF
except Exception:                                       # noqa: BLE001
    torch = None
    TF = None

SR = 16000
DUR = 1.0
LEN = int(SR * DUR)
N_CLASSES = 4
FEAT_SHAPE = None


def make_waveform(rng, cls):
    t = np.arange(LEN, dtype=np.float32) / SR
    phi = rng.uniform(0, 2 * np.pi)
    env = 0.55 + 0.45 * np.sin(2 * np.pi * rng.uniform(0.5, 3.0) * t + rng.uniform(0, 2 * np.pi))
    env = np.clip(env, 0.1, 1.0)
    if cls == 0:
        f = rng.uniform(180.0, 300.0)
        sig = (0.65 * np.sin(2 * np.pi * f * t + phi)
               + 0.25 * np.sin(2 * np.pi * 2 * f * t + rng.uniform(0, 2 * np.pi))
               + 0.10 * np.sin(2 * np.pi * 3 * f * t + rng.uniform(0, 2 * np.pi)))
    elif cls == 1:
        f = rng.uniform(650.0, 1100.0)
        sig = (0.70 * np.sin(2 * np.pi * f * t + phi)
               + 0.25 * np.sin(2 * np.pi * 2 * f * t + rng.uniform(0, 2 * np.pi)))
    elif cls == 2:
        f0 = rng.uniform(200.0, 420.0)
        f1 = rng.uniform(900.0, 1500.0)
        ph = 2 * np.pi * (f0 * t + 0.5 * (f1 - f0) * t * t / DUR) + phi
        sig = 0.8 * np.sin(ph) + 0.2 * np.sin(2 * ph)
    else:
        sig = np.zeros(LEN, np.float32)
        for _ in range(14):
            f = rng.uniform(120.0, 1800.0)
            sig = sig + rng.uniform(0.06, 0.16) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    sig = (sig * env).astype(np.float32)
    sig = sig + rng.normal(0, rng.uniform(0.015, 0.06), LEN).astype(np.float32)
    peak = float(np.abs(sig).max()) + 1e-8
    sig = sig / peak * rng.uniform(0.55, 0.95)
    return sig.astype(np.float32)


def make_dataset(n, seed):
    rng = np.random.default_rng(seed)
    xs = np.empty((n, LEN), np.float32)
    ys = np.empty((n,), np.int64)
    # 每类均衡
    for i in range(n):
        cls = i % N_CLASSES
        xs[i] = make_waveform(rng, cls)
        ys[i] = cls
    perm = rng.permutation(n)
    return xs[perm].copy(), ys[perm].copy()


def compute_features_orv(waves, device="cpu"):
    """ORV 音频前端：mel_spectrogram（R228）→ power_to_db（R231）。返回 [N,40,T] float32。"""
    x = T.tensor(waves.copy(), device=device)
    mel = T.mel_spectrogram(x, sample_rate=SR, n_fft=512, win_length=512,
                            hop_length=160, n_mels=40, power=2.0, center=True)
    db = T.power_to_db(mel, top_db=80.0)
    arr = np.asarray(db.to_numpy(), np.float32)
    return arr


def build_features(waves, device="cpu"):
    """ORV 前端 + 用训练集统计标准化（返回 [N,40,T] 与 [N,1,40,T] 供 CNN）。"""
    feat = compute_features_orv(waves, device=device)
    return feat


class AudioCNN(T.nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = T.nn.Conv2d(1, 8, 3, padding=1)
        self.c2 = T.nn.Conv2d(8, 16, 3, padding=1)
        self.fc = T.nn.Linear(16, N_CLASSES)

    def forward(self, x):
        h = T.relu(self.c1(x))
        h = T.avg_pool2d(h, 2, stride=2)
        h = T.relu(self.c2(h))
        h = T.adaptive_avg_pool2d(h, (1, 1))
        h = h.reshape(int(h.shape[0]), 16)
        return self.fc(h)


class TorchAudioCNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = torch.nn.Conv2d(1, 8, 3, padding=1)
        self.c2 = torch.nn.Conv2d(8, 16, 3, padding=1)
        self.fc = torch.nn.Linear(16, N_CLASSES)

    def forward(self, x):
        h = TF.relu(self.c1(x))
        h = TF.avg_pool2d(h, 2, stride=2)
        h = TF.relu(self.c2(h))
        h = TF.adaptive_avg_pool2d(h, (1, 1))
        h = h.reshape(int(h.shape[0]), 16)
        return self.fc(h)


def init_params(seed=0):
    rng = np.random.default_rng(seed)
    return {
        "c1w": rng.normal(0, 0.25, (8, 1, 3, 3)).astype(np.float32),
        "c1b": np.zeros(8, np.float32),
        "c2w": rng.normal(0, 0.18, (16, 8, 3, 3)).astype(np.float32),
        "c2b": np.zeros(16, np.float32),
        "fw": rng.normal(0, 0.18, (N_CLASSES, 16)).astype(np.float32),
        "fb": np.zeros(N_CLASSES, np.float32),
    }


def load_params_orv(model, w):
    # 原地写现有 Parameter 的 data（不要替换 Parameter 对象：Conv2d/Linear 是普通 object
    # 子类，替换属性不会更新父 Module 已登记的 parameter 列表 → move_module 漏搬）。
    for p, arr in ((model.c1.weight, w["c1w"]), (model.c1.bias, w["c1b"]),
                   (model.c2.weight, w["c2w"]), (model.c2.bias, w["c2b"]),
                   (model.fc.weight, w["fw"]), (model.fc.bias, w["fb"])):
        p.data = np.ascontiguousarray(arr, np.float32)


def load_params_torch(model, w):
    sd = model.state_dict()
    for k in ("c1w", "c1b", "c2w", "c2b", "fw", "fb"):
        pass
    model.c1.weight.data.copy_(torch.from_numpy(w["c1w"]))
    model.c1.bias.data.copy_(torch.from_numpy(w["c1b"]))
    model.c2.weight.data.copy_(torch.from_numpy(w["c2w"]))
    model.c2.bias.data.copy_(torch.from_numpy(w["c2b"]))
    model.fc.weight.data.copy_(torch.from_numpy(w["fw"]))
    model.fc.bias.data.copy_(torch.from_numpy(w["fb"]))


def eval_orv(model, X, y, device, bs=64):
    model.eval() if hasattr(model, "eval") else None
    correct = 0
    total = 0
    for s in range(0, len(y), bs):
        xb = T.tensor(X[s:s + bs].copy(), device=device)
        yb = T.tensor(y[s:s + bs].copy())
        logits = model(xb)
        pred = np.argmax(np.asarray(logits.to_numpy(), np.float32), axis=1)
        correct += int((pred == y[s:s + bs]).sum())
        total += len(y[s:s + bs])
    return correct / max(1, total)


def eval_torch(model, X, y, device, bs=64):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for s in range(0, len(y), bs):
            xb = torch.from_numpy(X[s:s + bs].copy()).to(device)
            logits = model(xb)
            pred = logits.argmax(dim=1).cpu().numpy()
            correct += int((pred == y[s:s + bs]).sum())
            total += len(y[s:s + bs])
    return correct / max(1, total)


def step_batches(y, batch_size, steps, seed=1234):
    """确定性的批次索引序列（ORV/PyTorch 共用，按 epoch 重洗牌）。"""
    rng = np.random.default_rng(seed)
    out = []
    order = np.arange(len(y))
    ptr = 0
    for _ in range(steps):
        if ptr + batch_size > len(y):
            order = rng.permutation(len(y))
            ptr = 0
        out.append(order[ptr:ptr + batch_size].copy())
        ptr += batch_size
    return out


def run_orv(model, X, y, idx_list, device, lr=1e-3, wd=1e-4):
    opt = T.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    losses = []
    t0 = time.perf_counter()
    for idx in idx_list:
        opt.zero_grad()
        xb = T.tensor(X[idx].copy(), device=device)
        yb = T.tensor(y[idx].copy())
        logits = model(xb)
        loss = T.nn.functional.cross_entropy(logits, yb)
        loss.backward()
        opt.step()
        losses.append(float(np.asarray(loss.to_numpy(), np.float32).reshape(-1)[0]))
    if device == "cuda":
        T._cuda().sync()
    dt = (time.perf_counter() - t0) / max(1, len(idx_list)) * 1e3
    return losses, dt


def run_torch(model, X, y, idx_list, device, lr=1e-3, wd=1e-4):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    losses = []
    t0 = time.perf_counter()
    for idx in idx_list:
        opt.zero_grad()
        xb = torch.from_numpy(X[idx].copy()).to(device)
        yb = torch.from_numpy(y[idx].copy()).to(device)
        logits = model(xb)
        loss = TF.cross_entropy(logits, yb)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu().numpy()))
    if device == "cuda":
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / max(1, len(idx_list)) * 1e3
    return losses, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--train", type=int, default=320)
    ap.add_argument("--val", type=int, default=96)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    dev = args.device
    if dev == "cuda":
        assert T._cuda() is not None and T._cuda().free_device_bytes() is not None, "CUDA 不可用"

    print("[R232] device=%s torch=%s" % (dev, torch.__version__ if torch is not None else "N/A"),
          flush=True)
    t_data = time.perf_counter()
    x_tr, y_tr = make_dataset(args.train, seed=args.seed)
    x_va, y_va = make_dataset(args.val, seed=args.seed + 1)
    print("[R232] waveforms train=%s val=%s in %.2fs" % (x_tr.shape, x_va.shape, time.perf_counter() - t_data),
          flush=True)

    t_feat = time.perf_counter()
    f_tr = build_features(x_tr, device=dev)
    f_va = build_features(x_va, device=dev)
    mean = float(f_tr.mean())
    std = float(f_tr.std() + 1e-5)
    f_tr = ((f_tr - mean) / std).astype(np.float32)[:, None, :, :]
    f_va = ((f_va - mean) / std).astype(np.float32)[:, None, :, :]
    # val 尺寸与 train 不同时 T 可能不同（同长度下相同 T）；若不同则 pad/crop 到同一 T
    if f_tr.shape[-1] > f_va.shape[-1]:
        f_va = np.concatenate([f_va, np.zeros((f_va.shape[0], 1, f_va.shape[2], f_tr.shape[-1] - f_va.shape[-1]), np.float32)], axis=3)
    elif f_va.shape[-1] > f_tr.shape[-1]:
        f_va = f_va[:, :, :, :f_tr.shape[-1]]
    feat_ms = (time.perf_counter() - t_feat) * 1e3
    print("[R232] ORV front-end: mel_spectrogram + power_to_db → train=%s val=%s (%.1f ms, mean=%.3f std=%.3f)"
          % (f_tr.shape, f_va.shape, feat_ms, mean, std), flush=True)

    idx_list = step_batches(y_tr, args.batch, args.steps, seed=args.seed + 7)

    w0 = init_params(seed=args.seed)
    orv_model = AudioCNN()
    load_params_orv(orv_model, w0)
    if dev == "cuda":
        from tgai_go.train.multimodal_train import move_module
        move_module(orv_model, "cuda")
    orv_losses, orv_ms = run_orv(orv_model, f_tr, y_tr, idx_list, dev, lr=args.lr, wd=args.wd)
    orv_acc = eval_orv(orv_model, f_va, y_va, dev)
    print("[R232] ORV  losses: first=%.4f last=%.4f  val_acc=%.3f  %.2f ms/step"
          % (orv_losses[0], orv_losses[-1], orv_acc, orv_ms), flush=True)

    result = {
        "device": dev, "steps": args.steps, "batch": args.batch, "train": args.train, "val": args.val,
        "feature_shape_train": list(f_tr.shape), "feature_shape_val": list(f_va.shape),
        "frontend_ms": feat_ms, "orv_losses": orv_losses, "orv_val_acc": orv_acc, "orv_ms_per_step": orv_ms,
        "orv_params": int(sum(int(np.prod(tuple(p.shape))) for p in orv_model.parameters())),
        "torch": torch.__version__ if torch is not None else None,
    }
    if torch is not None:
        t_model = TorchAudioCNN()
        load_params_torch(t_model, w0)
        if dev == "cuda":
            t_model = t_model.cuda()
        torch_losses, torch_ms = run_torch(t_model, f_tr, y_tr, idx_list, dev, lr=args.lr, wd=args.wd)
        torch_acc = eval_torch(t_model, f_va, y_va, dev)
        print("[R232] PyT  losses: first=%.4f last=%.4f  val_acc=%.3f  %.2f ms/step"
              % (torch_losses[0], torch_losses[-1], torch_acc, torch_ms), flush=True)
        n = min(len(orv_losses), len(torch_losses))
        diffs = np.abs(np.array(orv_losses[:n]) - np.array(torch_losses[:n]))
        result.update({
            "torch_losses": torch_losses, "torch_val_acc": torch_acc, "torch_ms_per_step": torch_ms,
            "loss_max_abs_diff": float(diffs.max()), "loss_final_abs_diff": float(diffs[-1]),
            "acc_abs_diff": float(abs(orv_acc - torch_acc)),
        })
        print("[R232] ORV vs PyT: max|Δloss|=%.3e final|Δloss|=%.3e |Δval_acc|=%.3f"
              % (diffs.max(), diffs[-1], abs(orv_acc - torch_acc)), flush=True)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)
        print("[R232] wrote", args.json, flush=True)
    return result


if __name__ == "__main__":
    main()
