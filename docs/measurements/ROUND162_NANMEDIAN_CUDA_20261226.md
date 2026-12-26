# R162 — `stats_ops.nanmedian(dim=None)` CUDA host-fallback

> **R179 更新（V100 已验证）**：配额恢复后 V100 已跑通；本文件中的 pending / 429 说明为历史。结果与修复见 `ROUND179_V100_VERIFY_AND_FIXES_20261226.md`。

> V100 探针（R161 后）：`nanmedian`（dim=None 与 dim=1）→ NotImplementedError；`logical_not` 的 CUDA 路径其实早就存在
> （探针传的是 `x > 0` 的 numpy bool 数组 → 走 CPU；`stats_ops.gt(x,0.0)` 得到 CUDA bool Tensor 再 logical_not 是 CUDA 的），
> `zeros_like/ones_like/full_like/empty_like` 在 CUDA 输入下也返回 CUDA — 这三个不需要改。

## 实现（`stats_ops.py`）

- 新 `_nanmedian_cuda(t)`：numpy `nanmedian` 值 → CUDA 0-d 壳；bw 同 CPU 约定：
  `mask_valid=~isnan(a)` → `flat=where(valid,a,inf)` → 排序取 `kk=(cnt-1)//2` → `target` → `pos = 首个 == target 的 valid 位置`
  → `dx[pos] = g` → h2d → `_acc`。
- `nanmedian` 入口：CUDA 时 `dim is None` → `_nanmedian_cuda(t)`；`dim` 非 None → 与 CPU 相同的
  `NotImplementedError("nanmedian(dim=...) 尚未实现")`（CPU 也未实现）。
- CPU 路径不变。

## 与 torch 的梯度约定（V100 实测确认）

torch.nanmedian（dim=None）反向：**grad 给「排序后中位数」所对应的那一个元素**（偶数个 valid 时取 lower middle）。
V100 实测：`[3,1,nan,0.5,4,-1]` → grad 在 index 1（值 1.0）；`[1,2,nan,5,9,0]` → index 1（值 2.0）；
`[2,4]` → index 0（值 2.0，lower）。与 ORV CPU 约定一致 → 直接对拍 torch。

## V100 验证（`tests/test_nanmedian_cuda_r162.py`，1 CUDA test）

`test_cuda_nanmedian_values_and_grad`：5 个 case（奇数 valid / 偶数 valid / 2-D 含 NaN）→ `T.nanmedian(cuda)` 值 +
grad 对拍 `torch.nanmedian(tx)`（CUDA）。
本地：`test_stats_ops_batch8.py` 10 passed（CPu 不回归）。

> 注：本轮 V100 验证时 ntfy 通道出现 429 限流（一小时内发消息太多）→ `v100_ops_client` 发送失败；
> 待限流恢复后补跑并回填结果（文档末尾更新）。
