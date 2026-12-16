# -*- coding: utf-8 -*-
"""Muon + AdamW 混合优化器（PyTorch `optim_v3` 语义）与通用参数路由。

背景：PyTorch 生产配方（`--optim muon`）不是"全参数 Muon"，而是把参数拆成两组：

  * Muon：2D 隐藏层权重矩阵（q/k/v/o_proj、FFN w1/w2/w3、MoE 专家、router、CSA 投影）
  * AdamW：embedding / lm_head（即使 2D）、所有 norm、bias、conv、门控标量、
    AttnRes 伪查询权重等

`split_params_for_muon` 按 PyTorch `optim_v3.split_params_for_muon` 的**名称+形状规则**
做路由（额外把名称含 `conv` 的参数强制给 AdamW —— ORV 把 conv 权重存成 2D，
而 PyTorch 的 Conv1d 权重是 3D，按 `min(shape)>1` 自然被排除，这里保持同一结果）。

`MixedMuonAdamW` 组合 ORV 的 `Muon` 与 `AdamW`：
  * 两套 base lr（`lr_muon` / `lr_adamw`），写 `opt.lr` 时按比例同时更新两者
    （对齐 PyTorch `Trainer.set_lr`：`lr * (base / args.lr)`）；
  * `.params` 为两组参数拼接（优化器自身的 zero_grad/step/bytes 统计用）；
  * 支持保存/恢复（由 v3_pretrain 的 save_optimizer/load_optimizer 调用）。
"""
import numpy as np


__all__ = ["split_params_for_muon", "MixedMuonAdamW", "named_params_from_tree"]


FORCE_ADAMW = ("embed", "lm_head", "norm", "ln1", "ln2", "conv")


def split_params_for_muon(named_params):
    """按 (name, param) 拆成 (muon_params, adamw_params, stats)。

    与 PyTorch `optim_v3.split_params_for_muon` 规则一致：
      ``use_muon = ndim==2 and min(shape)>1 and name.endswith('weight')
                   and not any(k in name for k in FORCE_ADAMW)``
    另外 ORV 的 conv 权重是 2D（(out,k)），所以名称含 conv 也强制 AdamW。
    """
    muon, adamw = [], []
    stat = {"muon_numel": 0, "adamw_numel": 0, "muon_tensors": 0,
            "adamw_tensors": 0, "muon_names": [], "adamw_names": []}
    for name, p in named_params:
        shape = tuple(int(s) for s in getattr(p, "shape", ()))
        is_matrix = (len(shape) == 2 and min(shape) > 1) if shape else False
        forced = any(k in str(name) for k in FORCE_ADAMW)
        use_muon = bool(is_matrix and str(name).endswith("weight") and not forced)
        if use_muon:
            muon.append(p)
            stat["muon_numel"] += int(np.prod(shape))
            stat["muon_tensors"] += 1
            if len(stat["muon_names"]) < 8:
                stat["muon_names"].append(str(name))
        else:
            adamw.append(p)
            stat["adamw_numel"] += int(np.prod(shape))
            stat["adamw_tensors"] += 1
            if len(stat["adamw_names"]) < 8:
                stat["adamw_names"].append(str(name))
    return muon, adamw, stat


def named_params_from_tree(tree, prefix=""):
    """把 ORV 参数树（嵌套 dict / list / Tensor）展平为 [(name, tensor)]。

    与 `CLI.params_of` 不同：**不去重**，保持完整路径；调用方需要去重（tie）时
    自己按 `id(tensor)` 处理（见 v3_pretrain._named_params_pyt）。
    """
    out = []
    if isinstance(tree, dict):
        for k, v in tree.items():
            key = ("%s.%s" % (prefix, k)) if prefix else str(k)
            out.extend(named_params_from_tree(v, key))
    elif isinstance(tree, (list, tuple)):
        for i, v in enumerate(tree):
            key = "%s[%d]" % (prefix, i)
            out.extend(named_params_from_tree(v, key))
    elif tree is not None:
        out.append((prefix or "root", tree))
    return out


class MixedMuonAdamW(object):
    """Muon（muon_params）+ AdamW（adamw_params）混合优化器。"""

    def __init__(self, muon_params, adamw_params, lr_muon=0.02, lr_adamw=3e-4,
                 weight_decay=0.1, betas=(0.9, 0.95), eps=1e-8, momentum=0.95,
                 ns_steps=5, adjust_mode="match_rms_adamw", ns_dtype="fp32",
                 state_dtype="fp32"):
        # 延迟导入避免 tgai_go.train 循环导入
        import tgai_go.train as T
        self.muon_params = list(muon_params)
        self.adamw_params = list(adamw_params)
        self.lr_muon_base = float(lr_muon)
        self.lr_adamw_base = float(lr_adamw)
        self.muon_adjust_mode = str(adjust_mode)
        self.muon_ns_steps = int(ns_steps)
        self.muon_ns_dtype = str(ns_dtype).lower()
        self.muon_state_dtype = str(state_dtype).lower()
        if self.muon_ns_dtype not in ("fp32", "fp16"):
            raise ValueError("muon ns_dtype 只支持 fp32 / fp16，收到 %r"
                             % (ns_dtype,))
        if self.muon_state_dtype not in ("fp32", "fp16"):
            raise ValueError("muon state_dtype 只支持 fp32 / fp16，收到 %r"
                             % (state_dtype,))
        self.muon = T.optim.Muon(
            self.muon_params, lr=self.lr_muon_base, momentum=float(momentum),
            nesterov=True, weight_decay=float(weight_decay),
            fp16_mom=(self.muon_state_dtype == "fp16"),
            ns_steps=self.muon_ns_steps, adjust_mode=self.muon_adjust_mode,
            ns_dtype=self.muon_ns_dtype)
        self.adamw = T.optim.AdamW(
            self.adamw_params, lr=self.lr_adamw_base, betas=tuple(betas),
            eps=float(eps), weight_decay=float(weight_decay))
        self.params = self.muon.params + self.adamw.params
        self.t = 0
        self.kind = "muon_adamw"

    # CosineLR 等调度器读写 optimizer.lr；这里映射成 PyTorch Trainer.set_lr 的比例缩放。
    @property
    def lr(self):
        return self.adamw.lr

    @lr.setter
    def lr(self, value):
        v = float(value)
        self.adamw.lr = v
        if self.lr_adamw_base > 0:
            self.muon.lr = v * (self.lr_muon_base / self.lr_adamw_base)
        else:
            self.muon.lr = self.lr_muon_base

    def zero_grad(self):
        self.muon.zero_grad()
        self.adamw.zero_grad()

    def step(self, *args, **kwargs):
        self.muon.step()
        self.adamw.step()
        self.t = int(_builtin_max(self.muon.t, self.adamw.t))

    def state_bytes(self):
        mb = self.muon.state_bytes() if hasattr(self.muon, "state_bytes") else 0.0
        if hasattr(self.adamw, "state_bytes"):
            ab = self.adamw.state_bytes()
        else:
            ab = 8.0 * sum(int(p.numel()) for p in self.adamw_params)
        return float(mb + ab)

    def muon_stats(self):
        return {"muon_params": len(self.muon_params),
                "adamw_params": len(self.adamw_params),
                "muon_lr": self.lr_muon_base, "adamw_lr": self.lr_adamw_base,
                "adjust_mode": self.muon_adjust_mode,
                "ns_steps": self.muon_ns_steps, "ns_dtype": self.muon_ns_dtype,
                "state_dtype": self.muon_state_dtype}


_builtin_max = max
