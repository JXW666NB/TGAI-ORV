# R133 — V100 CUDA 实测（UU 远程终端恢复）＋ CUDA 标量加减修复（`x+1` / `x-1` / `maximum` / `cosine_similarity`）

> 用户开了一个 **网易UU远程的 V100 终端窗口**（Windows Terminal `session1`，`PS C:\Users\Administrator>`）。
> 本轮通过它恢复 V100 访问（SSH / ntfy 隧道仍不可用），做 **torch 2.6 交叉验证 + CUDA 冒烟**，
> 抓到并修了一个 CUDA 核心 bug（标量加/减混用设备）。

## 0. 通道：UU远程 终端窗口（CUA）

- 窗口：`Microsoft.WindowsTerminal_8wekyb3d8bbwe!App` → 窗口 `session1`，CUA 用 **`paste()` + `pressKey('Enter')`** 输入
  （`typeText` 无效；`paste` 走剪贴板 Ctrl+V 可用）；读输出用 accessibility 的 Text 节点（只保留约 3–4 KB 尾部，
  长输出写文件后 `Get-Content` 小段读）。
- V100：`Tesla V100-PCIE-32GB`，驱动 580.88 / CUDA 13.0，32 GB，**空闲**（10 MiB / 0% util，无进程）→ 可做 GPU 测试。
- V100 Python 3.11.9 / torch 2.6.0+cu124（本地 torch 2.13 CPU）。
- 从 GitHub clone 最新仓库到 V100 `D:\orv_r133`（`git clone --depth 1`，~43 KiB/s 用了 ~2 分钟）→ 之后 `git pull` 同步。

## 1. 交叉验证（V100，torch 2.6）

| 套件 | 结果 |
|---|---|
| R121–R132 的 13 个测试文件（CPU，torch 2.6 oracle） | **83 passed**（7.1 s）|
| 仓库内 CUDA 测试（stats_ops_cuda / indexing_cuda / softmax_cuda / elementwise_math_cuda / shape_view_cuda / adamw_cuda_exact） | **42 passed**（6.6 s）|
| R133 新增 CUDA 标量测试 + stats/indexing/softmax（清洁 ff7d491 checkout） | **20 passed**（5.7 s）|
| 本地（torch 2.13 CPU）R121–R133 同批 | 82 passed, 3 skipped |

（注：clone 里只有 99 个测试文件——更早的测试没被 `git add -f` 到仓库；本轮用已有文件验证。）

## 2. CUDA 冒烟（新 op，V100）发现的问题

`x = T.tensor(np.array([[3.,4.],[-1.,2.]],np.float32)).cuda()`：

| 表达式 | 结果 |
|---|---|
| `vector_norm(x,2,dim=-1)` / `softmax` / `linear` / `conv2d` / `abs` / `relu` / `clamp(0,1)` / `x*2` / `x*0` | ✅ CUDA 输出 |
| **`x + 1`** | ❌ `RuntimeError: add 不能混用 CPU 和 CUDA 张量` |
| **`x - 1`** | ❌ 同上（`__sub__` 走 `self + (-_as_tensor(1))`）|
| **`1 - x`** | ❌ 同上（`__rsub__` 走 `_as_tensor(1) + (-self)`）|
| **`x.maximum(1e-8)` / `.minimum(1e-8)`** | ❌ 同上（`maximum` 先 `_as_tensor(other)` → CPU 标量；CUDA 公式 `0.5*(x+y+|x−y|)` 用 +）|
| **`cosine_similarity(x, x, dim=-1)`** | ❌ 同上（`denom.maximum(eps)`）|
| `mse_loss(x, x)` | ⚠️ 返回 **CPU** 标量（host-numpy 实现，d2h 计算）— **device drop** |
| `lgamma` / `cummax` / `relu6` / `linalg_det` | ⚠️ 输入 CUDA → 输出 **CPU** 张量（同上，host-numpy 实现） |

**根因**：`_add_cuda` 把非 Tensor 的 `other` 走 `_as_tensor(other)`（→ CPU 标量 Tensor）→ 混用检查报错。
PyTorch 语义是 `cuda_tensor + python_scalar` 合法（标量在设备上）。

## 3. 修复（`__init__.py`，R133 + R133b）

| 位置 | 修改 |
|---|---|
| `_add_cuda` | 非 Tensor 标量（int/float/np 标量，非 bool）→ `np.full(self.shape, float(x), float32)` 的 CUDA 张量 → 同形 `rt.add`（常量 `requires_grad=False`）；非标量非 Tensor 报 TypeError |
| `__sub__` | 标量：`self + (-float(other))`（走已修 path）；其它保持 `self + (-_as_tensor(other))` |
| `__rsub__` | 标量：`(-self) + float(other)`；其它不变 |
| `maximum` / `minimum` | `self` CUDA 且 `other` 是 python 标量 → 直接走 `0.5*(x ± y ± |x−y|)` 标量公式（不再经过 `_as_tensor(scalar)`）|

**验证**：`tests/test_cuda_scalar_arith_r133.py`（2 个 CUDA 测试，无 GPU 自动 skip）：
- `x+1, x-1, 1-x, 2.5+x, x+1.5, x-2.5, x+0.0` 结果 `device == "cuda"`，与 `torch` 广播结果 allclose（rtol 1e-6）
- `x.maximum(2.0)` / `x.minimum(2.5)` CUDA 对拍 torch；`cosine_similarity`（同/异向量）CUDA 对拍 `torch.nn.functional.cosine_similarity`（rtol 1e-5）
- V100：**2 passed**（与 stats/indexing/softmax 合跑 20 passed）；本地：2 skipped。

## 4. 仍待做（本轮未修，如实）

- host-numpy 新算子（losses_extra / activation_extra / linalg_ops / misc_ops / nn_functional_extra）在 CUDA 输入时
  **静默返回 CPU 张量**（device drop）——不是错误但会打断 CUDA 训练；需要统一策略（CUDA 内核 or 显式报错 / 转回 CUDA）。
- `mse_loss` 等尚未 CUDA 化。
- 以上标量修复未做 CUDA 反向/梯度验证（只验证前向值）。
- `embedding` 冒烟里出现的 "需要整数索引" 是冒烟脚本传参错误（index 用了 float），非 bug。
- CUDA 标量加的实现是「分配同形常量张量 + add 内核」，不是标量内核（可用但多一份分配）。
