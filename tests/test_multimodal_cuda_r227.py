# -*- coding: utf-8 -*-
"""R227 CUDA parity for multimodal (masked TinyVLM / train loop / .TG ckpt) + DiT.

Skip when no CUDA device.  V100 note: driver 580.88 async-exec bug — run with
CUDA_LAUNCH_BLOCKING=1.
"""
import numpy as np
import pytest

import tgai_go.train as T
from tgai_go.train import multimodal as MM
from tgai_go.train.diffusion import NoiseSchedule
from tgai_go.train import diffusion_dit as DD
from tgai_go.train.multimodal import TinyVLM
from tgai_go.train.multimodal_data import collate_image_text, vlm_text_loss
from tgai_go.train.multimodal_train import (
    ImageTextDataset, iter_batches, load_vlm_checkpoint, move_module,
    save_image_text_shard, save_vlm_checkpoint, train_vlm,
)

VOCAB, D_LM, IMG, PATCH, D_VIS, HEADS = 50, 24, 8, 4, 32, 4


def _has_cuda():
    try:
        rt = T._cuda()
        return bool(rt is not None and rt.free_device_bytes() is not None)
    except Exception:
        return False


CUDA = pytest.mark.skipif(not _has_cuda(), reason="没有可用 CUDA 设备")


def _rel(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    return float(np.abs(a - b).max()) / max(1e-9, float(np.abs(b).max()))


def _new_vlm():
    return TinyVLM(vocab_size=VOCAB, d_lm=D_LM, img_size=IMG, patch_size=PATCH,
                   d_vision=D_VIS, depth=1, n_heads=HEADS, depth_fusion=1)


def _grads_np(model):
    out = {}
    for n, p in model.named_parameters():
        g = p.grad
        out[n] = None if g is None else np.asarray(
            g.to_numpy() if hasattr(g, "to_numpy") else g, np.float32)
    return out


def _padded_batch():
    rng = np.random.default_rng(7)
    s = [
        {"images": [rng.normal(size=(3, IMG, IMG)).astype(np.float32)],
         "ids": [1, 2, 3], "labels": [2, 3, 4]},
        {"images": [rng.normal(size=(3, IMG, IMG)).astype(np.float32),
                    rng.normal(size=(3, IMG, IMG)).astype(np.float32)],
         "ids": [5, 6, 7, 8, 9], "labels": [6, 7, 8, 9, 10]},
    ]
    return collate_image_text(s, pad_id=0, ignore_index=-100)


@CUDA
def test_cuda_tinyvlm_masked_matches_cpu_fwd_bwd():
    np.random.seed(0)
    batch = _padded_batch()
    vlm_cpu = _new_vlm()
    sd = {k: v.copy() for k, v in vlm_cpu.state_dict().items()}
    lc = vlm_text_loss(vlm_cpu, batch)
    lc.backward()
    logits_cpu = vlm_cpu.text_logits(T.tensor(batch["images"]), batch["ids"],
                                     image_mask=batch["image_mask"],
                                     attention_mask=batch["attention_mask"]).to_numpy()
    g_cpu = _grads_np(vlm_cpu)

    vlm_gpu = _new_vlm()
    vlm_gpu.load_state_dict(sd)
    move_module(vlm_gpu, "cuda")
    assert all(getattr(p, "device", "cpu") == "cuda" for p in vlm_gpu.parameters())
    lg = vlm_text_loss(vlm_gpu, batch, device="cuda")
    assert getattr(lg, "device", "cpu") == "cuda"
    lg.backward()
    logits_gpu = vlm_gpu.text_logits(T.tensor(batch["images"], device="cuda"),
                                     batch["ids"], image_mask=batch["image_mask"],
                                     attention_mask=batch["attention_mask"]).to_numpy()
    g_gpu = _grads_np(vlm_gpu)
    assert np.isfinite(logits_gpu).all()
    assert _rel(logits_gpu, logits_cpu) < 3e-5
    assert _rel(np.asarray(lg.to_numpy()), np.asarray(lc.to_numpy())) < 1e-4
    for n in g_cpu:
        a, b = g_cpu[n], g_gpu[n]
        assert (a is None) == (b is None), n
        if a is not None:
            assert np.allclose(a, b, rtol=3e-4, atol=2e-5), (
                n, float(np.abs(a - b).max()), float(np.abs(b).max()))


@CUDA
def test_cuda_train_vlm_runs_and_cuda_ckpt_loads_on_cpu(tmp_path):
    np.random.seed(3)
    rng = np.random.default_rng(11)
    N = 8
    images = rng.normal(size=(N, 3, IMG, IMG)).astype(np.float32)
    ids_list = [[i % 7 + 1, (i * 3) % 17 + 1, 7 % VOCAB, 2, 9 % VOCAB] for i in range(N)]
    labels_list = [[(v + 1) % VOCAB for v in row] for row in ids_list]
    p = save_image_text_shard(str(tmp_path / "train.npz"), images, ids_list, labels_list)
    ds = ImageTextDataset(p)
    vlm = _new_vlm()
    res = train_vlm(vlm, ds, steps=6, batch_size=4, shuffle=True, seed=0,
                    lr=3e-3, device="cuda", grad_clip=1.0)
    assert res["device"] == "cuda" and len(res["losses"]) == 6
    assert all(np.isfinite(res["losses"]))
    assert all(getattr(p, "device", "cpu") == "cuda" for p in vlm.parameters())
    # 保存（CUDA 模型 → state_dict 自动 d2h）→ 加载进 CPU 新模型，logits 一致
    ck = str(tmp_path / "vlm_cuda.tg")
    save_vlm_checkpoint(ck, vlm, config={"vocab_size": VOCAB})
    vlm2 = _new_vlm()
    load_vlm_checkpoint(ck, vlm2)
    assert all(getattr(p, "device", "cpu") == "cpu" for p in vlm2.parameters())
    b = next(iter_batches(ds, batch_size=2, shuffle=False))
    o1 = vlm.text_logits(T.tensor(b["images"], device="cuda"), b["ids"],
                         image_mask=b["image_mask"],
                         attention_mask=b["attention_mask"]).to_numpy()
    o2 = vlm2.text_logits(T.tensor(b["images"]), b["ids"],
                          image_mask=b["image_mask"],
                          attention_mask=b["attention_mask"]).to_numpy()
    assert np.isfinite(o1).all()
    np.testing.assert_allclose(o1, o2, rtol=2e-4, atol=2e-4)


@CUDA
def test_cuda_adamw_fused_table_handles_reallocated_gradients():
    """R227 回归：fused AdamW 的指针表按真实设备指针缓存（旧实现按 Python id → 可能命中陈旧表）。"""
    rt = T._cuda()
    rng = np.random.default_rng(0)
    shapes = [(24,), (32, 24), (50, 24)]
    p0 = [rng.normal(0, 0.1, s).astype(np.float32) for s in shapes]
    grad_steps = [[rng.normal(0, 0.01, s).astype(np.float32) for s in shapes]
                  for _ in range(4)]

    def run(fused):
        rt.fused_adamw = fused
        ps = [T.tensor(a.copy(), requires_grad=True).cuda() for a in p0]
        opt = T.optim.AdamW(ps, lr=1e-2, weight_decay=0.01)
        outs = []
        for gs in grad_steps:
            junk = T.tensor(np.zeros((1024, 1024), np.float32), device="cuda")
            del junk                                     # 扰动分配器，让下一步的 grad 换地址
            for p, g in zip(ps, gs):
                p.grad = T.tensor(g.copy(), device="cuda")   # 每步新建 grad buffer
            opt.step()
            opt.zero_grad()
            outs.append(np.concatenate([p.to_numpy().ravel() for p in ps]))
        return outs

    a = run(True)
    b = run(False)
    rt.fused_adamw = True
    for x, y in zip(a, b):
        np.testing.assert_allclose(x, y, rtol=2e-5, atol=1e-6)


@CUDA
def test_cuda_dit_matches_cpu_and_trains():
    np.random.seed(0)
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2, 3, 8, 8)).astype(np.float32)
    t = np.array([3, 11], np.int64)
    dit_cpu = DD.DiT(in_ch=3, img_size=8, patch_size=4, d_model=32, depth=1, n_heads=4)
    sd = {k: v.copy() for k, v in dit_cpu.state_dict().items()}
    e_cpu = dit_cpu(T.tensor(x), t)
    (e_cpu * e_cpu).sum().backward()
    e_cpu_np = e_cpu.to_numpy()
    g_cpu = _grads_np(dit_cpu)

    dit_gpu = DD.DiT(in_ch=3, img_size=8, patch_size=4, d_model=32, depth=1, n_heads=4)
    dit_gpu.load_state_dict(sd)
    move_module(dit_gpu, "cuda")
    e_gpu = dit_gpu(T.tensor(x, device="cuda"), t)
    assert getattr(e_gpu, "device", "cpu") == "cuda"
    (e_gpu * e_gpu).sum().backward()
    e_gpu_np = e_gpu.to_numpy()
    g_gpu = _grads_np(dit_gpu)
    assert _rel(e_gpu_np, e_cpu_np) < 3e-5
    for n in g_cpu:
        a, b = g_cpu[n], g_gpu[n]
        # DiT 的梯度量级大（t_embed.fc2.bias ~ 1e2），CPU/CUDA 归约顺序差异 ~5e-5
        assert np.allclose(a, b, rtol=1e-3, atol=1e-4), (
            n, float(np.abs(a - b).max()), float(np.abs(b).max()))

    # 3 步 ε 训练在 CUDA 上跑得动（固定 batch）
    sched = NoiseSchedule(20, "linear")
    x0 = rng.normal(size=(2, 3, 8, 8)).astype(np.float32)
    xt, tt, eps = DD.make_diffusion_batch(sched, x0, rng)
    xt_t = T.tensor(xt, device="cuda")
    eps_t = T.tensor(eps, device="cuda")
    opt = T.optim.AdamW(dit_gpu.parameters(), lr=1e-3)
    losses = []
    for _ in range(3):
        opt.zero_grad()
        out = dit_gpu(xt_t, tt)
        d = out - eps_t
        loss = (d * d).mean()
        loss.backward()
        opt.step()
        losses.append(float(np.asarray(loss.to_numpy()).reshape(-1)[0]))
    assert all(np.isfinite(losses)), losses
