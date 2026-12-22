# R102 — M2 batch 5：数值/工具原语（nan_to_num、logcumsumexp、diff、bincount、searchsorted、addmm、outer、tensordot）

> 环境：本机 CPU，torch 2.13.0+cpu 作 oracle。新增 `python/tgai_go/train/numeric_ops.py`。
> 延续 R83/R84/R85/R95 的 op parity 批次：CPU host 参考 + ORV autograd；CUDA 明确 NotImplementedError。

## 1. 新增 op（11 个）

| op | torch 对应 | 语义 / 实现要点 |
|---|---|---|
| `T.nan_to_num(x, nan=0.0, posinf=None, neginf=None)` | `torch.nan_to_num` | NaN→nan；±inf→±float32 max（默认）；**梯度仅原值有限处通过**（被替换位置 grad 0，与 torch 一致） |
| `T.isnan / T.isinf / T.isfinite(x)` | 同名 | 返回 **bool Tensor**（ORV 支持 bool dtype）；无梯度 |
| `T.logcumsumexp(x, dim)` | `torch.logcumsumexp` | 前向 `np.logaddexp.accumulate`；反向 `dx_j = Σ_{i≥j} g_i·exp(x_j−y_i)`。i≥j 时 `x_j−y_i≤0` → 无溢出。O(n²) host 参考 |
| `T.diff(x, n=1, dim=-1, prepend=None, append=None)` | `torch.diff` | n 阶差分；prepend/append 常数（标量或同 ndim）；反向做 n 次伴随（adjoint）再裁掉 padding |
| `T.bincount(x, weights=None, minlength=0)` | `torch.bincount` | 1-D 非负整数；无 weights→int64 计数；weights→float32，**对 weights 可微** `dL/dw_i = g[x_i]`；float/负数报 RuntimeError |
| `T.searchsorted(seq, values, *, out_int32=False, right=False, side=None, sorter=None)` | `torch.searchsorted` | 1-D 序列透传 numpy（支持 sorter、values 任意 shape）；ND 序列按 batch 广播逐行；int64 输出 |
| `T.addmm(input, mat1, mat2, *, beta=1, alpha=1)` | `torch.addmm` | `β·input + α·(mat1@mat2)`（ORV 算子组合→自动可微）；input 支持 (n,m)/(m,)/标量 |
| `T.outer(a, b)` | `torch.outer` | 1-D×1-D → [n,m]；`a.reshape(-1,1) * b.reshape(1,-1)`（ORV 广播） |
| `T.tensordot(a, b, dims=2)` | `torch.tensordot` | dims 支持 int / ([a_dims],[b_dims]) / (int,int) / 0；`permute+reshape+matmul` 组合，自动可微 |

## 2. 对拍结果（torch 2.13 CPU；`tests/test_numeric_ops_batch5.py` **24 passed**）

- 前向：`assert_allclose` ≤1e-6（logcumsumexp rtol 2e-6）。
- 梯度：≤2e-5（logcumsumexp grad rtol 2e-5）；`nan_to_num` 与 torch **逐位相等**
  （含 NaN/±inf 位置 grad=0 的验证）。
- **logcumsumexp 极值**：`[[1000,-1000,0],[-500,500,500]]` 前向全有限、与 torch rtol 1e-6；
  grad 与 torch 一致（rtol 1e-4）→ 验证不溢出。
- **diff**：n=1/2 × dim=0/1 前向+梯度；prepend/append（1 元素）前向+梯度；n>长度报 RuntimeError。
- **bincount**：计数与 torch 逐位（int64）；weights 前向一致；**torch 的 bincount 没有 autograd**
  （`derivative for aten::bincount is not implemented`），ORV 版实现了 weights 梯度
  （`dL/dw_i = g[x_i]`，测试直接对公式断言）。
- **searchsorted**：left/right/side、1-D 序列 + 2-D values、2-D 序列 + 2-D values 都与 torch 逐位相同
  （int64 dtype）。
- **addmm**：beta=0.5/alpha=1.5 前向 + 三个输入梯度；1-D input 广播。
- **outer**：前向 + 两输入梯度。
- **tensordot**：5 组 dims/shape（dims=1、dims=2、([2,1],[0,2])、([0],[1])、dims=0 外积）前向形状/值 +
  对 a,b 的梯度均与 torch 一致。

## 3. 边界（明确未做）

- **CUDA 未实现**（全部 `_require_not_cuda` → NotImplementedError）。
- `searchsorted: out_int32=True`、ND 序列的 `sorter` 未实现（明确报错）；1-D sorter 透传。
- `diff` 的 prepend/append 不支持求导（传入 requires_grad Tensor 会 NotImplementedError）。
- `logcumsumexp` 反向 O(n²) 内存/时间（host 参考；长序列需分块版）。
- `bincount` 对 `input` 的非负整数要求比 torch 略严：显式检查并报中文错误；torch 会报
  "input must be non-negative" RuntimeError 类似。
- 未做 `kthvalue/median/quantile`、`linalg`、FFT（下一批候选）。
