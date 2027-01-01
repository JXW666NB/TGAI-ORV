# 后端移植指南（Vulkan / ROCm / 新硬件）

> 目标：**接一个新后端，不需要改训练代码一行**。所有算子调用都走
> `tgai_go.train.backend.get()`，新后端只要实现接口即可。

## 1. 接口分三层（先看这个，别被 79 个方法吓到）

| 层 | 数量 | 说明 |
| --- | --- | --- |
| **核心 core** | **54** | dense 模型训练必做。少一个就跑不起来 |
| **可回退 fallback** | 8 | 融合核（silu_mul / fused_rope / attn_mask_softmax）。可先不实现，走组合路径，会慢一些 |
| **可选 optional** | 17 | MoE 专用。不做 MoE 可以完全不理会 |

实测（R252）：`backend.report(numpy_ref.make())` → 核心 **54/54**、fallback **8/8**、可选 MoE **0/17**、
`trainable_dense=True`（R252 前是 36/54；optional 留给 MoE 后端）。

`python/tgai_go/train/backend.py` 是后端这件事的唯一出处，一段文件三件事：契约（`GROUPS` /
能力位 / `report` / `missing`）、登记与发现（内置工厂表 `BUILTIN_BACKENDS` / 登记表 / 缓存 /
活动后端）、探测（`backend.probe([...])`：不抛异常、不改活动后端，只做构造 + 体检）。

## 1.1 扩展能力（R243 起，不在 79 个旧方法内）

79 个方法只覆盖旧 dense/MoE 主干。R226 起新增的算子/原生内核（elementwise、pool、conv、
fft/stft、多模态/音频/视觉辅助算子）不在其中，过去直接经 `_cuda()` 调具体 CUDA 运行时。
现在 `backend.py` 增加**显式能力表**，接入新后端时先看这张表：

| 能力名 | 探测方法（实例上须全部可调用） | 未支持时的约定 |
| --- | --- | --- |
| `fp16_gemm` | `_fp16_state`、`_sgemm_f16` | `T.amp` 相关扩展不可用；应回退 fp32（闸门待接入） |
| `native_kernels` | `_load_optional_module`、`launch`、`empty` | **已接入（R249 provider 化）**：`native_ready()` 返回 False / 入口返回 None 时调用方走组合回退；23 个公开入口经 `ops_provider` 登记为 cuda provider（§1.2） |
| `native_attention` | `ensure_attn_nop` | 融合 attention 不可用/回退通用路径（闸门待接入） |
| `moe_ops` | `moe_topk`、`grouped_nn`、`grouped_nt`、`grouped_tn` | MoE 相关算子不可用（闸门待接入） |

```python
from tgai_go.train import backend
r = backend.report(inst)             # 含 r["capabilities"] 能力表
backend.supports(inst, "native_kernels")
backend.require_capability(inst, "native_kernels", what="native_kernels.unary")  # 不支持 → 清晰 RuntimeError
```

R252：参考后端 `numpy_ref` 因为 core 54/54 需要 `ensure_attn_nop` 可调用，但它**没有设备内核**，
所以用类属性 `CAPABILITIES = {"native_attention": False, ...}` 把能力显式收紧为 False
（`backend.capabilities()` 只允许把属性探测到的能力**收紧**为 False，不能把没有的能力谎报为 True）。
新后端同理：设备路径没真机验证前，不得声明能力为 True。

`native_kernels.native_ready()` 已接入该闸门（例如 `TG_BACKEND=numpy_ref` 下为 False，不会假装 CUDA 内核可用）。
R249 起 `native_kernels` 的 23 个公开入口已登记为 cuda 后端的 provider，扩展算子经 `ops_provider` 按
`(op, backend, dtype, caps)` 分派（§1.2）；`functional_batch_r226.py` 已迁移到该层，CPU/非 CUDA 走组合回退。
`fp16_gemm` / `native_attention` / `moe_ops` 三个能力键目前仍是登记/探测，尚未逐个接到算子路由层。

**边界**：`native_kernels` 仍是唯一原生实现（CUDA）；provider 层解决的是「按后端/能力分派 + 不静默跨后端 +
不新增裸 CUDA」，不代表 R226–R242 的所有扩展算子都已完成迁移（剩余清单见 §1.4），CUDA 仍是唯一内核实现。

## 1.2 扩展算子 provider 分派层（R249，`ops_provider.py`）

`python/tgai_go/train/ops_provider.py` 基于 `dispatch.py`（同一张登记表与缓存，不重复造轮子）把「扩展算子
调原生内核」变成 `(op, backend, dtype, caps, cc, prio) → callable` 分派。`backend.py` 导出别名；
导入 `backend` / `ops_provider` **不会** eager 导入或编译 `native_kernels`（native provider 是懒包装，
只有真正调用时才 import）。

### API

| API | 说明 |
| --- | --- |
| `register_provider(op_name, backend, fn, *, caps=None, min_cc=None, max_cc=None, dtype=None, prio=0)` | 登记 provider；`backend="*"` 为任意后端通用回退；`caps` 值可为 bool 或 `(min,max)` 区间；`prio` 大者优先 |
| `resolve_provider(op_name, backend=None, *, caps=None, arch=None, dtype=None, strict=False, instance=None)`（别名 `resolve`） | 解析 provider：默认回退模式无命中返回 `None`；`strict=True` 抛 `ProviderError`（说明缺什么能力/为何后端不匹配/修法） |
| `require_provider(...)` | `strict=True` 的快捷方式 |
| `list_ops(backend=None)` / `providers(op_name=None, backend=None)` / `report(backend=None, *, caps=None, arch=None, instance=None)` | 诊断：已登记 op 列表 / provider 明细 / 活动后端+caps+provider 统计（均可 JSON 序列化） |
| `clear()` | 测试用：清空 dispatch 登记与缓存并补回内置 native provider |

`backend` 模块导出：`backend.ops_provider`（模块本身）、`backend.register_provider`、
`backend.resolve_provider`、`backend.require_provider`、`backend.list_ops`、`backend.providers`、
`backend.provider_report`（`backend.report(inst)` 仍是 79 方法体检，不变）。

### 语义（测试钉死，见 `tests/test_backend_provider_r249.py`）

* **活动后端同源**：`backend=None` 时后端名取 `backend.selected_name()`（`TG_BACKEND` > 已激活 > `"cuda"`，
  与 `backend.get()` 一致）；`caps` 未显式给时从当前实例 `backend.capabilities(inst)` 取；`arch` 可由
  实例属性 `arch/cc/compute_capability` 或就绪实例的 `device_caps()` 推导，也可显式传。
* **不静默跨后端**：dispatch 只查 `(op, 当前后端)` 与 `(op, "*")`。`native.*` 只登记在 `backend="cuda"`；
  `TG_BACKEND=numpy_ref`（或任意名字不是 `cuda` 的 fake 后端）即使能力表全 True 也解析不到 native
  provider —— 回退返回 `None`，strict 报 `ProviderError`。显式指定其他后端时不会构造/切换活动实例；
  未传 `caps`/`instance` 时按空能力表处理（保守）。
* **回退链不变**：`native.*` provider 内部仍调 `native_kernels` 的入口；不可用/不适用（`TG_NO_NATIVE=1`、
  非 f32、形状非法、编译失败）返回 `None`，调用方继续走组合实现，与迁移前一致。
* **缓存与自愈**：解析复用 `dispatch` 的 `(op, backend, dtype, arch, caps)` 缓存；`dispatch.clear()` 后
  下一次 `ops_provider` 调用自动补回内置 native 登记。`plugin.op` 与本层共用登记表，op 名不要撞车
  （本层约定 `native.` 前缀）。

### 内置 native provider（cuda；`caps={"native_kernels": True}`；懒包装）

| op | `native_kernels` 入口 | 组 |
| --- | --- | --- |
| `native.unary` | `unary` | 逐元素 |
| `native.pool1d` / `native.pool2d` / `native.pool3d` / `native.adaptive_pool2d` / `native.adaptive_pool3d` | 同名 | 池化 |
| `native.extreme` | `extreme` | 极值归约 |
| `native.conv2d` / `native.conv_transpose1d` | 同名 | 卷积 |
| `native.instance_norm` | 同名 | 归一化 |
| `native.pad` / `native.unfold` / `native.glu` / `native.bicubic2d` | 同名 | 形状 / 插值 / 门控 |
| `native.overlap_add` / `native.fft_real` / `native.ifft_packed` / `native.spectrum_power` / `native.mel_project` / `native.stft_forward` / `native.istft_core` | 同名 | 音频 / FFT / STFT |
| `native.slice_axis_fwd` / `native.slice_axis_bwd` | 同名 | 切片 |

共 23 个；调用约定与 `native_kernels.<entry>` 完全一致（参数/返回值不变），只是多了一层后端/能力分派。
`tests/test_backend_provider_r249.py::test_native_entries_cover_all_public_kernel_entrypoints`
保证 `NATIVE_ENTRIES` 与 `native_kernels.__all__` 的公开函数一致（新增原生入口必须同步登记）。

### 迁移示例（`functional_batch_r226.py`，R249 已迁移）

```python
def _native_provider_call(op_name, *args, **kwargs):
    from . import ops_provider as _ops_provider
    fn = _ops_provider.resolve(op_name)          # 当前后端无 provider → None
    if fn is None:
        return None
    return fn(*args, **kwargs)

def hardsigmoid(input):
    x = _as_tensor(input)
    if getattr(x, "device", "cpu") == "cuda":
        res = _native_provider_call("native.unary", "hardsigmoid", x)
        if res is not None:
            return res
    ...  # CPU / 回退：组合实现（不变）
```

该模块已无 `from .native_kernels import ...`，也不在 CI allowlist 中；CPU 行为与迁移前一致
（`tests/test_ops_batch_r226.py` 的 torch 对拍 + `tests/test_backend_provider_r249.py` 的 numpy 期望值/梯度，
且在 `TG_BACKEND=numpy_ref` 下照常工作）。新增扩展算子请直接按此模式：`ops_provider.resolve("<op>")`
→ 非 None 调用 → None 走组合实现；**不要**再 import `native_kernels` 或直接使用 CUDA 运行时。

## 1.3 CI 门禁：禁裸 CUDA（R249）

```bash
python tools/check_backend_isolation.py          # 人读摘要；违规 exit 1
python tools/check_backend_isolation.py --json   # JSON 报告（ok/violations/stale/legacy/totals...）
```

扫描 `python/tgai_go/train/*.py`，只统计**代码**（注释/字符串不计；f-string 表达式仍按代码抓）：

| 规则 | 抓什么 |
| --- | --- |
| `cuda_call` | `_cuda()`（`def _cuda` 定义不算） |
| `cuda_import` | `from .cuda import` / `import tgai_go.train.cuda` / `from . import _cuda` 等 |
| `raw_ptr` | `._ptr` |
| `kernel_launch` | `.launch(...)` |
| `load_optional_module` | `_load_optional_module` |
| `native_import` | 直接 `from .native_kernels import ...` / `import tgai_go.train.native_kernels` |

**冻结 legacy allowlist**（写在脚本 `LEGACY_ALLOWLIST`，按「文件 × 规则 × 数量」）：

* 未在 allowlist 的文件出现任意命中 → `new_file` 违规；
* allowlist 文件某规则实际数 > 基线 → `increase` 违规；**只许减不许增**；
* 实际数 < 基线 → 不算违规，但列入 `stale`，请同步收紧 `LEGACY_ALLOWLIST` 锁住收益；
* 当前基线（R249，`functional_batch_r226.py` 迁移后）：**51 文件 / 1273 处**：
  `cuda_call=168, cuda_import=65, raw_ptr=746, kernel_launch=266, load_optional_module=3, native_import=25`。
  * 核心运行时：`cuda.py` 721、`native_kernels.py` 268、`__init__.py` 93；
  * provider 网关豁免：`ops_provider.py` 1（仅 1 处 `native_kernels` 懒导入，见 §1.2）；
  * 其余 47 个历史扩展/工具文件共 190 处（待迁移，见 §1.4）。
* **不得**为新增代码往 allowlist 加条目；迁移完成的模块应从 allowlist 移除或归零。

`tests/test_backend_isolation_r249.py` 用临时假文件验证：6 类规则都能抓到、注释/字符串不误报、
新文件/新增用量必红、数量下降允许、当前仓库 exit 0、已迁移模块零违规。

## 1.4 剩余待迁移清单（R249 基线）

`functional_batch_r226.py` 已迁移（原 7 处 `native_import` → 0）。以下为其余历史文件（数量 = 裸用法命中数，
按基线倒排）。优先迁移直接 import `native_kernels` 的 9 个扩展模块（`native_import` 共 23 处）：
`activation_extra` 1、`audio_ops` 10、`conv` 1、`indexing` 1、`interp` 1、`layers_extra` 2、`pad` 1、
`shape_extra` 1、`vision_video_ops` 5。其余 47 个非核心文件明细：

| 文件 | 命中 | 规则分布 |
| --- | ---: | --- |
| `indexing.py` | 16 | cuda_call=3, cuda_import=12, native_import=1 |
| `amp_mlp.py` | 15 | cuda_call=1, raw_ptr=9, kernel_launch=5 |
| `stats_ops.py` | 15 | cuda_call=6, cuda_import=9 |
| `audio_ops.py` | 10 | native_import=10 |
| `zero.py` | 10 | cuda_call=1, raw_ptr=7, kernel_launch=2 |
| `v3_pretrain.py` | 8 | cuda_call=8 |
| `doctor.py` | 7 | cuda_call=5, cuda_import=2 |
| `v27_train.py` | 7 | cuda_call=6, cuda_import=1 |
| `numeric_ops.py` | 6 | cuda_import=6 |
| `opt_extra.py` | 6 | cuda_call=5, cuda_import=1 |
| `dist.py` | 5 | cuda_call=2, cuda_import=1, kernel_launch=2 |
| `elementwise_math.py` | 5 | cuda_call=3, cuda_import=2 |
| `linalg_ops.py` | 5 | cuda_import=5 |
| `ops_cuda.py` | 5 | cuda_call=1, kernel_launch=4 |
| `vision_video_ops.py` | 5 | native_import=5 |
| `activation_extra.py` | 4 | cuda_import=3, native_import=1 |
| `layers_extra.py` | 4 | cuda_call=1, cuda_import=1, native_import=2 |
| `param_group.py` | 4 | cuda_call=2, cuda_import=2 |
| `shape_view.py` | 4 | cuda_call=2, cuda_import=2 |
| `amp_api.py` | 3 | cuda_call=1, cuda_import=2 |
| `misc_ops.py` | 3 | cuda_import=3 |
| `nn_ops.py` | 3 | cuda_call=1, cuda_import=2 |
| `qwen.py` | 3 | cuda_call=3 |
| `redux_extra.py` | 3 | cuda_call=2, cuda_import=1 |
| `v3_train_cli.py` | 3 | cuda_call=3 |
| `apilist.py` | 2 | cuda_call=1, cuda_import=1 |
| `conv.py` | 2 | cuda_call=1, native_import=1 |
| `dist_p2p.py` | 2 | cuda_call=2 |
| `functional_extra.py` | 2 | cuda_import=2 |
| `optim_polaris.py` | 2 | cuda_call=1, cuda_import=1 |
| `plugin.py` | 2 | cuda_import=1, kernel_launch=1 |
| `v3_flash_op.py` | 2 | cuda_call=2 |
| `v3_ops.py` | 2 | cuda_call=2 |
| `v3_scatter.py` | 2 | cuda_call=1, cuda_import=1 |
| `dist_nccl.py` | 1 | cuda_call=1 |
| `graph_train.py` | 1 | cuda_call=1 |
| `int8_adamw_gpu.py` | 1 | cuda_call=1 |
| `int8_offload.py` | 1 | cuda_call=1 |
| `interp.py` | 1 | native_import=1 |
| `layer_graph.py` | 1 | cuda_call=1 |
| `multimodal_train.py` | 1 | cuda_call=1 |
| `ops_native.py` | 1 | cuda_call=1 |
| `opt_fp16mv.py` | 1 | cuda_call=1 |
| `pad.py` | 1 | native_import=1 |
| `qk_clip.py` | 1 | cuda_call=1 |
| `shape_extra.py` | 1 | native_import=1 |
| `v3_moe.py` | 1 | cuda_call=1 |

核心运行时（`cuda.py` 721 / `native_kernels.py` 268 / `__init__.py` 93）暂按基线冻结；后续
`native_kernels` 拆组、`plugin.op_native` 等也按同一门禁逐步迁移（每次迁移后收紧 allowlist）。

## 2. 最小接入步骤

```python
# 你的后端模块
class MyBackend:
    name = "vulkan"          # 或 "rocm"
    def empty(self, shape, dtype): ...
    def h2d(self, arr, dtype): ...
    # ... 按 backend.core_methods() 逐个实现

def make():
    return MyBackend()

# 登记
from tgai_go.train import backend
backend.register("vulkan", make)
```

然后：

```bash
python -c "from tgai_go.train import backend; print(backend.probe(['numpy_ref']))"  # 内置后端可直接探测；新后端先 register 再 probe
TG_BACKEND=vulkan python -m tgai_go.train.doctor         # 算子级自检
TG_BACKEND=vulkan python tools/accept.py --quick         # 端到端验收
```

## 3. 语义契约（每条都必须一致，否则数值对不上）

* 缓冲区是**连续行优先**，默认 float32；`h2d/d2h` 同步；`sync()` 之前其余操作异步；
* `sgemm(A,B)` = `A @ B`；**`gemm_nt(A,B)` = `A[M,K] @ B[N,K]^T`**；`gemm_tn(A,B)` = `A[K,M]^T @ B[K,N]`；
* `*_strided_batched` 的 batch 维在**最外层**；
* `softmax_lastdim` 沿最后一维、数值稳定（先减最大值，我们的 CUDA 版就是这么做的）；
* `read_scalar` 只能读 size==1 的缓冲；
* 反向算子的梯度布局与前向输出一致。

**参考实现**：`python/tgai_go/train/backends/numpy_ref/`（包，按组一模块）
（R252：core 54/54 + fallback 8/8，纯 numpy，语义已用测试对齐 —— 照抄结构换掉底层调用即可）。

## 4. 各后端的具体差异

### CUDA（已完成，作为基准）
cuBLAS 做 GEMM，NVRTC 运行时编译融合核，CUDA Graph 捕获整个 step。

### ROCm / HIP（最省力的一个）
| 项 | 改动 |
| --- | --- |
| 运行时 | `libcuda.so` → `libamdhip64.so`，`cuLaunchKernel` → `hipLaunchKernel`（ctypes 层换个库名 + 函数名） |
| GEMM | `libcublas` → `librocblas`；`cublasSgemm` → `rocblas_sgemm`（注意 row/col-major 约定相反，转置标志要翻） |
| 编译 | NVRTC → **hipRTC**（API 形状几乎一样） |
| 内核 | 我们现有 CUDA 内核多数可直接用 HIP 编译；**注意 wavefront 64**（AMD）而不是 warp 32 |
| 显存 | HIP 的 `hipMalloc`/`hipMemcpy` 对应关系一一对应 |

**风险点**：我们内核里写死了 `__shfl_xor_sync(mask, ..., 32)` 的 warp 假设（softmax/attention 用了 warp-per-row），
AMD wave64 需要改成 `__builtin_amdgcn_ds_bpermute` 或按 64 重写规约。

### Vulkan（最费力的一个）
Vulkan 没有 cuBLAS/NVRTC，**一切都要自己来**：

| 项 | 需要做什么 |
| --- | --- |
| 内存 | `VkDeviceMemory` + staging buffer 做 h2d/d2h；需要自己管内存池（我们是 GpuBuf 引用计数） |
| GEMM | 自己写 tiled GEMM（shared memory + register blocking），或接第三方（如 clspv/glslang 编译的 SPIR-V 库） |
| 内核 | GLSL/SPIR-V。我们的 kernel 是 CUDA C，**需要重写或经 HIP→SPIR-V 工具链** |
| 调度 | 没有 stream 概念，用 command buffer + fence；`sync()` 对应 `vkWaitForFences` |
| 精度 | float32 一律可用；fp16/bf16 需要 `shaderFloat16`/`storageBuffer16BitAccess` 特性，且**累加必须手动升 fp32** |
| 现状 | 仓库里 `shaders/` 只有矩阵乘的骨架 ⇒ **从核心 54 个方法起步，先跑通 dense 前向，再谈融合核** |

**建议顺序**：Vulkan 先只做「核心里的 GEMM + 逐元素 + 归约 + softmax」，
用 `backend.probe(["vulkan"])` / `backend.report(inst)` 看进度，能把 `accept.py` 的形状矩阵跑绿再往下做。

## 5. 验收标准（新后端要过这几关）

| 关卡 | 命令 | 判据 |
| --- | --- | --- |
| 接口齐 | `backend.report(inst)` / `backend.probe([name])` | 核心方法 54/54（`trainable_dense=True`）|
| 算子数值 | `TG_BACKEND=x python -m tgai_go.train.doctor` | 12/12 PASS |
| 端到端 | `TG_BACKEND=x python tools/accept.py --quick` | 6/6 PASS |
| 与 CUDA 对比 | 同输入跑 `tools/profile_step.py --gpu` | 每步 relerr ≤1e-5 |
| 性能 | 600 步计时 | 达到 CUDA 的 ≥50% 才值得继续优化 |

## 6. 不要做的事

* ❌ 不要为了新后端改训练代码（`examples/`、`__init__.py` 的算子调用点）——那正是这层抽象存在的意义；
* ❌ 不要在核心层里偷偷用 numpy 顶替（`numpy_ref` 是模板，不是产品后端）；
* ❌ 不要跳过 `doctor` 直接跑训练 —— 数值坏了很难回溯是哪一层。

---

## 参考后端（`backends/numpy_ref/`）的覆盖度（R252 实测）

`python -c "from tgai_go.train import backend; from tgai_go.train.backends import numpy_ref; r = backend.report(numpy_ref.make()); print(r['core'], r['fallback'], r['optional'], r['trainable_dense'])"`
→ `(54, 54) (8, 8) (0, 17) True`

| 组 | 已实现/总数 | 模块 |
| --- | --- | --- |
| 内存/拷贝 | 7/7 | `memory.py` |
| 形状/布局 | 5/5 | `memory.py` |
| 归约 | 4/4 | `memory.py` |
| GEMM | 9/9 | `linalg.py` |
| 逐元素 | 10/10 | `elementwise.py` |
| 归一化 | 2/2 | `norm.py` |
| 注意力 | 7/7 | `attention.py` |
| 融合核（可回退） | 8/8 | `fusion.py` |
| 嵌入/损失 | 6/6 | `embed_loss.py` |
| 优化器 | 2/2 | `optim.py` |
| 内部/调试 | 2/2 | `introspect.py` |
| MoE（可选） | 0/17 | 未做（本 PR 不碰 MoE） |
| **合计** | **62/79**（core 54/54 + fallback 8/8） | 守护测试 `tests/test_backend_numpy_ref_dense_r252.py` |

**怎么读这张表**：`numpy_ref` 是接口模板，不是产品后端 —— 它用 numpy 把「接口长什么样、数值该怎么算」
写清楚；参考实现用 float64 中间量，对拍按 rtol/atol 断言（不是逐位复刻 CUDA 内核的舍入顺序）。
设备端内核（hipRTC / MFMA / 显存分配）属于 [NEEDS_HARDWARE_CHECK]，文档与代码均不声称可用。
`optional` 的 17 个 MoE 方法未实现：`trainable_dense=True` 只覆盖 dense 模型。
