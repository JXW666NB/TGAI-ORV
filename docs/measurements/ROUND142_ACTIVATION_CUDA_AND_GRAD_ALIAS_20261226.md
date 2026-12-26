# R142 — activation_extra CUDA 路径（10 函数）＋ 抓到一个 CUDA autograd 梯度别名 bug（`_acc` in-place add）

> V100 探针：R126 `activation_extra` 的 8 个函数（relu6/hardtanh/celu/hardshrink/softshrink/xlogy/
> xlog1py/entr）在 CUDA 输入时**静默返回 CPU 张量（device drop）**；logsigmoid/logaddexp2 抛
> NotImplementedError（依赖的 softplus/logaddexp 是 CPU-only）。tanhshrink/softmin 已是 CUDA 组合。
> 本轮补 CUDA 路径 → 过程中抓到 1 个 **CUDA autograd 通用 bug** 并修。

## 1. activation_extra CUDA 路径（`activation_extra.py`）

全部用 tensor-op 组合（CUDA where R136 + 标量算术 R133）；边界梯度按 torch 用 mask 常量：

| 函数 | CUDA 实现 |
|---|---|
| relu6 | `where(0<x<6, x, where(x>=6, 6, 0))`（边界 grad 0） |
| hardtanh | `where(lo<x<hi, x, where(x<=lo, lo, hi))` |
| celu | `where(x<0, α(exp(clamp(x/α,max=0))−1), x)`（clamp 防 exp 溢出） |
| hardshrink | `where(|x|>λ, x, 0)` |
| softshrink | `where(x>λ, x−λ, where(x<−λ, x+λ, 0))` |
| logsigmoid | 分段 where：x>0 → −log(1+exp(−x))；x≤0 → x−log(1+exp(x))（两侧 clamp 防溢出） |
| xlogy | custom node：值 `where(x==0,0,x·log y)`；梯度按 torch：`dx=log y`（x==0 且 y≤0→0），`dy=x/y` |
| xlog1py | custom node：值 `where(x==0,0,x·log1p y)`；`dx=log1p y`，`dy=x/(1+y)`（不掩码） |
| logaddexp2 | `m + log(1+exp(−d·ln2))/ln2`，`d=|a−b|`，`m=(a+b+d)/2` |
| entr | 值 = CPU 公式（x<0 → −inf）；梯度显式 d（x==0→+inf，x<0→nan，同 torch） |

### 修的问题（V100 首跑 4 failed → 全过）

1. **where 标量走 CPU 分支**：`T.where(cond, 6.0, 0.0)`（x/y 都是 CPU 标量）→ `where()` 看 x/y device 都是 cpu → 走 CPU 分支返回 CPU 张量 →
   外层 where 混设备报错。→ `_act_where` 里若 x/y 非 cuda 直接调 `_where_cuda`（它会把 0-d 标量 .cuda()）。
2. **logaddexp2 max 符号写错**：`(a+b−|a−b|)/2` 是 min 不是 max → 改 `+d`。
3. **logsigmoid 在 x=0 梯度错**：`min(x,0)−log1p(e^{−|x|})` 形式中 |x| 的 sign(0)=0 → x=0 处 grad 1（torch 0.5）→ 改分段 where。
4. **xlogy / xlog1py 的梯度语义与 torch 不符（CPU 老实现也错）**：torch 实测 `xlogy`: `dx=log(y)`（**x==0、y>0 时也算**），
   `x==0 & y<=0 → 0`；`dy=x/y`（0/0→nan）。CPU 旧实现把 x==0 的 dx、dy 都掩 0 → 错。`xlog1py`：`dx=log1p(y)`、`dy=x/(1+y)` 全程不掩码。
   → 修 CPU + CUDA 两边；R126 测试的 xlogy b.grad 断言（原来写死 0）改为与 torch 对拍（0/0→nan）。

## 2. ★ 抓到的通用 bug：CUDA autograd 梯度缓冲别名（`_acc` in-place add）

logaddexp2 公式改对后梯度仍错（呈"换位"）。逐步探针（V100）：
- `(a−b).abs()` 单独梯度 ✓；`a + (a−b).abs()` ✓；但 `a + b + (a−b).abs()` 的 a.grad 变成**常数 1**（应 1+sign）。
- 根因：`__add__.bw` 把**同一个 `g` 缓冲**传给 `_acc(grads, self, g)` 与 `_acc(grads, other, g)`；而 `_acc` 在
  `old is None` 时直接 `grads[id(node)] = g` → **grads[a] 与 grads[b] 是同一个 GpuBuf**。
  之后另有路径给 a 追加梯度 → `rt.add_(old, g2)` **就地**改了这个共享缓冲 → 同时也改了 b 的梯度；
  a+b 这对路径再把 b 的 −s 加回去 → 净效果常数 1。
- **修复**：`_acc` 的累加改成 out-of-place：`grads[id(node)] = rt.add(old, g)`（不再原地改已存的梯度缓冲）。
  代价：撤回 2026-11-15 的 in-place 优化（多消费者节点会多分配）；正确性优先。`_bcast_fuse_apply`（默认关的 fuse）未动。
- 同源影响：**tensor-tensor `maximum`/`minimum`** 用 `(a+b±|a−b|)/2` 恒等式，梯度同样受影响 → 修后对拍 torch 通过。

### 回归测试 `tests/test_cuda_grad_alias_r142.py`（2 CUDA tests）
- `test_cuda_add_abs_gradient_aliasing`：`(a+b+(a−b).abs())*0.5` 的 a.grad/b.grad 对拍 torch；且确认不是常数 0.5
- `test_cuda_maximum_minimum_gradient_tensor_aliasing`：`a.maximum(b)` / `a.minimum(b)` 梯度对拍 torch

## 3. V100 验证（torch 2.6.0+cu124）

- `tests/test_activation_extra_cuda_r142.py`（6 CUDA tests）+ `test_cuda_grad_alias_r142.py`（2）+ `test_activation_extra_r126.py`（8 CPU）→ **16 passed**
- 全 CUDA 回归（R133/R135/R136/R137/R138/R139/R141 + stats/indexing/softmax/elementwise/shape_view/adamw + activation + alias）：**71 passed**
- 本地：CPU `test_activation_extra_r126.py` 8 passed（改后）；`test_losses_extra_r128.py` 7 passed

## 4. 传输 / 提交说明

GitHub 在 R142 期间不可达（`Failed to connect ... github.com:443`）→ 用 **ntfy 通道分块上传**：
`kind=put` 每块 2000B 到 `D:\orv_ops\up\*.part`（ntfy 单消息 ≤4096B），再 py 脚本拼回并校验 sha256
（activation_extra.py 0ec6b28c… 17283B、r126 测试 97…、r142 测试 60…）。`_acc` 的 `__init__.py` 大文件用
**py 补丁脚本**（1416B）在 V100 原地 replace。GitHub 恢复后本地 commit 再 push。

## 5. 边界

- activation_extra 的 CUDA 路径是组合实现（where 的 mask 走 numpy→h2d；每调用读 x.to_numpy() 判条件）—— 值/梯度对但性能一般。
- xlogy/xlog1py CUDA custom node 的广播用 `rt.unbroadcast` 支持（未单独测广播情形）。
- `_acc` out-of-place 可能让多消费者节点的反向内存/时间略增（未测）。
- R126 CPU 的 xlogy 梯度语义修正改变旧行为（旧实现本来就与 torch 不一致）。
- 仍有 host-numpy ops（misc_ops/linalg_ops/nn_functional_extra 部分）CUDA 未接；未做 device guard 全扫。
