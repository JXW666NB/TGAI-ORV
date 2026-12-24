# R121 — Tensor dtype 转换 API（torch 风格 `.half()/.float()/.bfloat16()/.double()/.int()/.long()/.bool()/.byte()/.to(dtype)`）

> 用户重审要求：对齐 PyT 通用算子 + 严格语义；真 AMP 要能 cast。审计发现 `Tensor` 没有任何 dtype 转换方法：
> `x.half()` / `x.float()` / `x.bool()` 等直接 AttributeError；`x.to('float16')` 会把字符串当 device 走 CUDA 报错。
> torch 里这是最常用的基础 API（AMP 的 cast、loss/label 处理）。
> torch 2.13 CPU oracle 逐项对拍。

## 1. 新增（`python/tgai_go/train/__init__.py` 末尾 R121 块 + dtype/to_numpy 小改）

| API | 行为（对齐 torch） |
|---|---|
| `x.half()` | float16 舍入（`astype(float16)` 的 round-to-nearest-even），`dtype == torch.float16`，`to_numpy()` 返回 float16 ndarray；**可微**（梯度按 fp16 舍入回传）；可继续用于 ORV 算子（softmax/exp/+ 等按 fp32 计算） |
| `x.bfloat16()` | bf16 舍入（7 位尾数，用 `dtypes.f32_to_bf16_bits` round-to-nearest-even），`dtype == torch.bfloat16`；与 torch bf16→f32 逐位一致 |
| `x.float()` | 回 float32（清掉精度标签） |
| `x.double()` | `dtype == torch.float64`、`to_numpy()` float64（**标签**：ORV 浮点主存储是 fp32 → 值仍是 fp32 精度，见§5） |
| `x.int()` / `x.long()` | int32 / int64，向零截断（`-2.9 → -2`），去梯度（torch 同）；整数 dtype 存于 numpy int 数组 |
| `x.bool()` / `x.byte()` | bool（`!=0`）/ uint8；去梯度 |
| `x.to(dtype)` | 接受 str（`"float16"`/`"bfloat16"`/`"int64"`…）、`DType`（`T.float64`）、`np.float16` 等 numpy 标量类型、`np.dtype`、内置 `float/int/bool` |
| 原 `x.to("cpu")` / `x.to("cuda")` | 保留为 `Tensor._to_device`（叶子级设备迁移）；`to` 现在同时支持 `to(device)`、`to(device, dtype)`、`to(dtype=...)`、`to("cpu")`（同设备 no-op） |

实现要点：
- CPU 上 fp16/bf16 的**数值**存为 float32（舍入后的值）+ `_dtype` 精度标签 → ORV 现有全部 fp32 算子不用改就能继续算 `.half()` 张量；
  `dtype` property / `to_numpy()` 读 `_dtype`（与 R111 CUDA bool 的 `_dtype` 机制一致）。
- `.half()`/`.bfloat16()` 记录 `_parents` 并自定义 backward（舍入再回传）→ 梯度可流到 fp32 master（`a.half()*2` 梯度 = 2.0）。
- `.int()/.long()/.bool()/.byte()` 用既有整数/布尔 Tensor 存储（`Tensor(arr.astype(np.int32), dtype='int32')`）→ `to_numpy` 返回对应 numpy dtype。

## 2. 验证（`tests/test_tensor_dtype_cast_r121.py` **7 passed**，torch 2.13 CPU oracle）

- `.half()`：`to_numpy()` float16、与 `torch.tensor(X).half().numpy()` 逐位相等；`0.1 → 0.09997559`；`.half().half()` 幂等
- `.bfloat16()`：与 torch bf16→float 逐位相等；`1e30` 在 bf16 有限而 fp16 溢出为 inf（同 torch）
- `.int()`/`.long()` 截断方向、`.bool()`、`.byte()` 与 torch 相同；int/bool 转换 `requires_grad is False`
- `.float()` / `.double()` 的 dtype 标签、`.double().to_numpy()` float64
- `.to(...)`：str / np.float16 / `T.float64` / `dtype=` 关键字 / `to("cpu", T.float64)` / `to("cpu")` no-op
- autograd 经 `.half()` 流过：`(a.half()*2).sum().backward()` → grad=[2,2,2]；`.half()` 张量可继续做 softmax（对拍 torch）
- 既有子集 87 passed（dtypes / stats / amp_api / conv_autocast / elementwise / shape / nn_ops / api_completeness）无回归

## 3. 回归

- 本机全量：**1704 passed, 113 skipped, 23 failed**（23 = 同一批 pre-existing；较 R120 的 1697 +7 = 新测试）。

## 4. 边界（如实）

- **ORV 浮点主存储是 float32**：`.half()`/`.bfloat16()` 的 `to_numpy()` 返回 fp16/bf16 值、`dtype` 正确，但内部 `data` 仍是 float32
  （不省显存，非真 fp16 存储）；`.double()` 是 dtype 标签（值仍 fp32 精度，非 64 位精度）。真低精存储需后续（CUDA fp16 buffer）。
- 运算结果 dtype 传播未完全按 torch 的 promote（如 `.half() + 1.0` 结果 dtype 报 float32 — ORV 数值按 fp32 计算）；
  `.half()` 张量 `to_numpy()` 返回 fp16 但 `.float()` 后回 fp32。
- CUDA 路径的 `.half()` 未接（CUDA 分支代码写了近似：fp32 buffer+标签，但本机无 GPU 未验证）。
- `.byte()` 是 uint8（`torch.uint8`），编号未在 `_DTYPES` 注册（`str(dtype)` = "torch.uint8" 由 DType.name 给）。
