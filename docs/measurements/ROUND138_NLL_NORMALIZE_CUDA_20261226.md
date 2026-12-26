# R138 — `nll_loss` / `normalize` 的 CUDA 路径（`_cuda_guard` 清空到只剩 `one_hot`）

> R135–R137 已把 mse/l1/smooth_l1/huber/bce_with_logits/bce/kl_div CUDA 化；剩下的 `nll_loss`、`normalize`
> 本轮补上。V100 实测中发现 normalize 零行梯度 nan（sqrt(0) 反传 0/0）→ 用 `where` 修。

## 1. 实现（`losses_extra.py`）

### `_nll_loss_cuda(a, tgt, weight, ignore_index, reduction)`
CUDA 无 gather 内核 → **one-hot mask 组合**：
```
oh = zeros(N,C); oh[arange(N), idx] = 1   （idx = target，ignored→0；numpy 里构造）
elem = -(x * oh_t).sum(axis=1)            # CUDA mul + sum(dim=1)
```
- weight：`wv = where(valid, wt[idx], 0)` → h2d float → `elem *= wv`；无 weight → `elem *= valid`
- reduction：none → elem；sum → `elem.sum()`；mean → `elem.sum()/denom`（denom = `wt[idx][valid].sum()` 或 `valid.sum()`；denom=0 → `ssum*0`）
- 支持 input 1-D（reshape(1,C)）；错误信息同 CPU（长度不一致 RuntimeError、越界 IndexError）
- autograd 经 `(x*oh).sum` 自动流回 a

### `_normalize_cuda(t, p, dim, eps)`
- p=2：`sq = (t*t).sum(dim, keepdim)`；`zero = sq < eps²`；
  **零行**：`sq_safe = where(zero, 1.0, sq)` → `nrm = sqrt(sq_safe)`（在 1 处开方，反传有限）→ `denom = nrm.maximum(eps)` → `y = where(zero, 0.0, t/denom)`
  （先散 where 掩值/梯度；不这样写 sqrt(0) 反传 0/0 → nan，V100 实测）
- p=1：`t.abs().sum(...)`；p=inf：`t.abs().max(...)`；其它 p：`(t.abs()**p).sum()**(1/p)`（无零行特殊处理）
- denom = `nrm.maximum(eps)`（CUDA 标量 maximum，R133b）

### `_cuda_guard` 现状
只剩 `one_hot` 仍 CUDA 报错（`test_losses_cuda_r135.py` 的 guard 用例已收窄到它）。

## 2. V100 验证（`tests/test_losses_cuda_r138.py`，4 CUDA tests，无 GPU skip）

V100（torch 2.6.0+cu124）：`tests/test_losses_cuda_r138.py + r137 + r135` → **14 passed**（4 + 6 + 4）。

- `test_cuda_nll_loss_reductions_and_grads`：mean/sum/none 值对拍 `F.nll_loss(cuda)`；mean/sum 的 x.grad 对拍
- `test_cuda_nll_loss_ignore_index_and_weight`：ignore_index=-100 的 mean（值+grad）；
  weight [1,2,0.5] CUDA + ignore（值+grad）；none+ignore → 忽略行 0 无 nan
- `test_cuda_normalize_p2_values_and_grads`：p=2 dim=1 值对拍；`(y*y).sum().backward()` 的 x.grad 对拍
- `test_cuda_normalize_other_p_and_zero_row`：p=1/inf/3 值对拍；**零行**：y=0、grad=0（有限，无 nan）与 torch 一致

**自审抓到并修**：第一次 V100 跑 → ① torch `F.nll_loss` 要 target 也在 cuda（测试写法问题，改 `torch.tensor(...,device="cuda")`）；
② normalize 零行 grad 是 nan（不是 0）→ 用 `sq_safe` where 修（见上）。修后全过。

**本地**（无 CUDA）：7 passed, 4 skipped（`test_losses_extra_r128 + test_losses_cuda_r138`）。
**全量**：见 CHANGELOG R138 行。

## 3. 边界

- nll_loss CUDA：one-hot mask 构造走 numpy → h2d（O(N·C) 额外内存/传输）；无 gather 内核，性能一般。
- normalize CUDA：零行判定用 `sq < eps²`；`0 < norm < eps` 的极小非零行会被当零行处理（值 0；torch 是 t/eps）——边界差。
  非 p=2 的零行未做特殊处理（梯度可能 nan）。
- target 可为 CPU int64 Tensor（`_raw(tgt)` 只取 numpy）；若 target 是 CUDA 也走 `to_numpy()`。
- `one_hot` 仍 CUDA 报错；`masked_select`/gather 类 CUDA 仍未实现。
