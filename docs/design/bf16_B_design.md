# ORV 显存杠杆设计：梯度 bf16 存储（方案 A）与 bf16 权重 + fp32 master（方案 B）

- 状态：**设计文档（未实现）**；本文只读分析 + 方案设计，不改 `python/` 下任何文件、不跑 GPU/训练。
- 日期：2026-12-04（行号快照 16:16 +08:00）。
- 仓库：`D:\DSH-Workspace\TGAI-对话档案\_tgai_orv`（包 `tgai_go.train`）。
- **行号可信度声明**：分析期间（16:13）`python/tgai_go/train/cuda.py` 与 `__init__.py` 被其它进程改过一次
  （cuda.py 563,098→565,326 B、`__init__.py` 279,289→280,153 B，行号整体 +~20）。
  本文行号取自 16:16 快照；**每条引用同时给了符号名**，若行号漂移请以符号名定位。
- 证据强度标记：**【实测】**=仓库内已有测量记录/文档；**【代码】**=`file:line` 可直接核对；
  **【推算】**=基于已实测线性律的算术外推（本文不重复测量，也未实跑）；**【待验证】**=需要实测确认。

---

## 0. 结论速览（TL;DR）

| 问题 | 结论 |
|---|---|
| 11.16 B/参数能否降到 ~8–9？ | **能，靠方案 A（梯度 bf16 存储）**：11.16 → **9.16 B/参数**（默认 m8v16 状态）；叠加**已实现**的 `--opt int8sqrt`（2.125 B/参数）→ **8.22 B/参数**【推算，锚定实测斜率】 |
| 方案 A 省多少 | 恰省 **2.0 B/参数**（fp32 梯度 4 → bf16 2）。3.1–3.3B 级 ≈ **−5.8~6.2 GiB**；5.07B ≈ **−9.4 GiB**【推算，锚定实测】 |
| 方案 B（bf16 权重 + fp32 master） | **通常不省内存，而且更糟**：GPU 侧 2(bf16 权重)+4(fp32 master)+2(bf16 梯度)=**8 B/参数 = 现 fp32 权重+梯度**，零收益；不要 master 则**训练停滞**（更新量 < bf16 ULP）；master 放主机才省 2 B/参数，但每步多 4 B/参数 PCIe（5B ≈ 20 GB/步 ≈ +1 s/步），且被现有 `--opt int8offload`（同量级 PCIe 换 2.125 B/参数）**严格支配** ⇒ **不做** |
| 方案 C（其它每参数字节） | 除 A 外**没有值得做的单项**：fp16 梯度 = 同样 2 B 但更差；fp8/ int8 梯度 = 需新 dtype+缩放链路、风险高，列研究项；int8sqrt 已做；`block=256` 只省 0.094 B/参数；ZeRO/offload/激活 bf16 要么是多卡项、要么不是每参数项 |
| 推荐路径 | **P0 基线 → P1 内核（默认关）→ P2 核心+训练器接线+验收 → P3 DP 原生 bf16 归约（可选/多卡前必做）→ P4 文档发布**。全程 opt-in，flag 关闭必须**逐位不变**。总工作量 **4.5–6 人日**，核心风险在 P2（autograd 叶子梯度表示） |
| 关键工程点 | ① 转换必须发生在**反向中叶子梯度就绪那一刻**（峰值就在 `backward()` 结束，见 `zero.py:54-55,1029`），否则一分不省；② 转换后必须 **`grads.pop(id(node))`**，否则 fp32 缓冲仍被 dict 引用、峰值不降；③ 消费者必须用**不扩张访问器**，否则 `_gpu` 属性会静默升回 fp32（见 `__init__.py:1222-1236`） |

---

## 1. 基线事实（已确认，本文不重测）

### 1.1 显存线性律与分解

- ORV：`显存 = 1.25 + 10.39·P GiB`（P 单位为十亿参数，R²=1.00000）⇒ **11.16 B/参数**；
  PyT：`−0.32 + 10.70·P` ⇒ 11.49 B/参数。来源：`docs/measurements/scale_curve_orv_vs_pyt_20261204.md:18-26`、
  `docs/measurements/AUDIT_ORV_3B_20261203.md:72-80`。
- 分解（ORV 线性项）：**fp32 权重 4 + fp32 梯度 4 + int8gpu(m8v16) 状态 3.0625 = 11.0625 B/参数**，
  余下 ≈0.1 B/参数是 scale 数组/池开销。实测斜率 11.16 与之吻合。
- 数值锚点【实测】：
  - 3.13B（53L）`--opt int8gpu`：**35.39 GiB / 1.207 s**；50L(2.86B) int8：33.52 GiB / 1.114 s
    （`docs/measurements/AUDIT_ORV_3B_20261203.md`、`_review/ORV_4090_3B_BENCH_20261203.md` 的追加段）。
  - 3.32B（48L）m8v16：**35.74 GiB**；同配置 int8sqrt：**32.76 GiB（−2.98 GiB）**
    （`docs/measurements/INT8SQRT_20261204.md:37-44`）。
  - 5.07B（46L）`--opt int8offload`：**38.61 GiB / 1.89 s**，GPU 侧"权重+梯度 ≈37.7 GiB"，主机状态 10.03 GiB，
    每步 ≈21 GB PCIe 往返（`docs/measurements/bench_5b_4090_offload.md:30-42`、`python/tgai_go/train/int8_offload.py:19`）。
- 单卡 4090 48GB（47.40 GiB 可用）硬上限：按 8 B/参数（权重+梯度）≈ **5.2B**
  （`docs/measurements/bench_5b_4090_offload.md:44-50`）；按 11.16 B/参数全口径 ≈3.95B，
  实际因激活/碎片在 4.3B 附近 OOM。

### 1.2 优化器状态档位（都已存在）

| 档位 | 字节/参数 | 数值状态 | 证据 |
|---|---:|---|---|
| `--opt adamw`（fp32 m/v） | 8.0 | 基准 | `__init__.py:5408`（class AdamW） |
| `--opt fp16mom --opt-state bf16` | 4.0 | 可用（fp16 会下溢，默认 bf16） | `v3_pretrain.py:1694-1711` |
| `--opt int8gpu`（m8v16，默认） | **3.0625** | 可用 | `int8_adamw_gpu.py:72-75`、`cuda.py:3047`（`adamw_multi_m8v16`） |
| `--opt int8sqrt` | **2.125** | **有损，已对拍**：40 步对 fp32 真值 loss 最大偏 3.38e-2、末步 1.08e-2、gnorm 平均相对偏 2.55%；100 步末步 loss 偏 3.7e-3、gnorm 5.17%，不发散 | `docs/measurements/INT8SQRT_20261204.md:58-71`；`v3_pretrain.py:1682-1693`；`cuda.py:2938`（`adamw_multi_i8sqrt`） |
| `--opt int8offload` | GPU 侧 ~0（每 chunk 共享缓冲）+ 主机 2.125 | 与 int8gpu int8 逐位一致；每步 ≈2× 状态字节 PCIe | `int8_offload.py:1-25,147-187` |
| 纯 `int8`（线性 v） | 2.125 | **实测发散**（v 下溢），仅 `--allow-lossy-int8` 可开 | `v3_pretrain.py:1656-1661`、`cuda.py:3021-3027` 注释 |

> 即"优化器状态"这条路已经走到 2.125 B/参数，且 int8sqrt 是有损档；再往下（1 B 级）没有现成实现。

### 1.3 AMP 现状（为什么它不省显存）

- ORV AMP 只把 **GEMM 输入** cast 成 fp16，**参数/激活/梯度全程 fp32**，不需要 GradScaler
  （`amp_api.py:4-33` 对照表；`v3_pretrain.py:1736-1747`）。
- `--amp gemm` 额外缓存 **fp16 权重影子**：5B 约 **+9.4 GiB**，48GB 卡直接 OOM
  （`docs/measurements/bench_5b_4090_offload.md:23-24`）；1.5B 约 +3 GiB（`v3_pretrain.py:1390-1394` 帮助文本）。
  ⇒ 大模型上 `--amp tf32` 是唯一零显存开销的 tensor-core 路径（`v3_pretrain.py:1740-1747`、`amp_api.py:78-96`）。
- bf16 GEMM 内核**存在**（`cuda.py:9072` `_sgemm_bf16`、阈值 `cuda.py:157-162`、影子/epoch `cuda.py:8982-9052`），
  但训练器**固定 fp16 且显式忽略 `TG_BF16`**：因为 `Int8AdamWGpu.step()` 没接 `_bf16_step_boundary()`，
  直接开会让 bf16 权重影子跨步变旧、梯度静默错（`v3_pretrain.py:1758-1774`；`__init__.py:5304` `_bf16_step_boundary`）。
  这条与方案 B 直接相关（见 §4.3）。

---

## 2. 摸底：参数/梯度/优化器/裁剪/DP 的真实数据流（file:line）

### 2.1 张量存储：fp32 是唯一一等公民，bf16 只是"存储压缩"

- `Tensor` 的槽位：`data / grad / requires_grad / _parents / _bwd / device / _gpu_raw / _lazy_T / _lazy_shape / _bf16_store / _bf16_shape`
  （`__init__.py:712-713`）。CUDA 张量 `data=None`，数据在 `_gpu`（fp32 `GpuBuf`），`_gpu_raw` 是它的底。
- `_from_gpu` 构造设备张量（`__init__.py:764-788`）；`empty_gpu` 只分配设备内存、不建宿主副本
  （`__init__.py:4018-4035`，3B 级权重装载必需）。
- **已经有一套 bf16 存储压缩机制**（当前只用于激活）：
  - `_gpu` 属性：若 `_bf16_store` 非空，读的时候**临时**升回 fp32，不缓存（`__init__.py:1222-1236`）；
  - `compact_bf16()`：`fp32 → bf16(uint16)` 并存、释放 fp32（`__init__.py:1238-1258`）；
  - 往返误差上界 **2^-9 ≈ 1.95e-3（实测 1.954e-03）**（`__init__.py:1226-1229,2215`、`cuda.py:9024-9031`）；
  - 开关 `bf16_act_store()` / `--bf16-act`（`__init__.py:2210-2232`、`v3_pretrain.py:1446-1453`）。
  - **注意**：`_gpu` 属性对 bf16 存储是"自动扩张"语义 —— 任何仍按老代码读 `p.grad._gpu` 的消费者会**静默分配一份 fp32**
    （峰值回涨且被统计到 live）。方案 A 必须绕开这一点（见 §3.2）。
- `Parameter` 只是 `Tensor` 子类（`__init__.py:4010-4015`）；**V3 模型的参数其实不是 `Parameter`**：
  `CLI.build()` 用 `T.tensor(..., requires_grad=True)` 直接建张量（`v3_train_cli.py:327,344,347,358-402`），
  `params_of()` 再摊平并按 `id()` 去重（`v3_train_cli.py:408-443`）。
  ⇒ **不能用 `isinstance(Parameter)` 判断"哪些叶子该转 bf16"**，必须显式登记（§3.2）。

### 2.2 梯度：什么时候写、怎么写

- CUDA 反向主循环：`Tensor._backward_cuda()`（`__init__.py:1379-1451`）。
  - 拓扑序：对所有可达节点做后序 DFS，再 `reversed(topo)` 从 loss 往输入走（`__init__.py:1396-1408`）。
  - 每个节点拿到累积后的 `g`；对中间节点调 `node._backward(g, grads)` 后**立刻** `grads.pop` 释放
    （`__init__.py:1435-1447`，注释记录"中间梯度曾占 11.23 GiB、峰值≈2 倍"）。
  - **叶子（`node._backward is None`）才写 `.grad`**（`__init__.py:1423-1429`）：
    - 首份：`node.grad = Tensor._from_gpu(g, requires_grad=False)`（1425）——直接把缓冲挂上，不拷贝；
    - 已存在：`node.grad = Tensor._from_gpu(rt.add(node.grad._gpu, g))`（1429）——分配新缓冲（多 backward/梯度累积路径）。
  - **叶子在反向序里被访问时，它的全部贡献都已到齐**（贡献来自它的消费者，消费者在 `reversed(topo)` 里排在叶子之前）
    ⇒ **`grads[id(node)]` 在叶子访问时刻就是最终梯度**，这是"转换点"的唯一权威位置（与 `dist.py:1082-1097` 的 missing 语义一致）。
- 梯度贡献累加：`_acc(grads, node, g)`（`__init__.py:2253-2267`）——
  首份直接挂缓冲，后续 `rt.add_(old, g)` **就地累加**（注释记录：以前每份都新分配+拷贝，一次反向多 37.7 MB 级往返）。
  ⇒ 反向过程中，梯度的 fp32 累加器在 `grads` dict 里；峰值出现在 `backward()` 结束（全部叶子梯度都在）。
- CPU 分支：`.grad` 是 numpy 数组（`__init__.py:860-887`），本设计**只做 CUDA**。
- 缺梯度：MoE 未路由专家/冻结参数不会被写 `.grad` ⇒ 保持 `None`，优化器跳过（`int8_adamw_gpu.py:94-98`）。

### 2.3 优化器内核：`ps/gs` 就是 `float*`

三个融合内核（一次发射更新全部参数；per-tensor 指针数组 + 块偏移二分定位）：

| 内核 | 签名里的 p/g | 字节/参数 | 证据 |
|---|---|---|---|
| `adamw_multi_m8v16` | `ps` → `float* p`，`gs` → `const float* g` | 1+2+4/64=3.0625 | `cuda.py:3047-3092`（`float* p = (float*)ps[ti]; const float* g = ...gs[ti];`），Python 封装 `cuda.py:10605-10671` |
| `adamw_multi_i8sqrt` | 同上 | 2+8/64=2.125 | `cuda.py:2938-3015`，封装 `cuda.py:10528`（`sqrt_v=True` 时发射它） |
| `adamw_multi_int8` | 同上 | 2.125（v 线性，发散档） | `cuda.py:2839-2916` |
| `adamw_update_multi`（fp32 m/v） | 同上 | 8.0 | `cuda.py:1395-1435`，封装 `cuda.py:10064-10107` |
| `adamw_update_multi_f16`（fp16 动量） | 同上 | 4.0 | `cuda.py` ≈3134 起（`adamw_update_multi_f16`），封装 `adamw_multi_f16` |

- 内核里读梯度的唯一位置：`float gi = g[i] * grad_scale;`（m8v16 `cuda.py:3075-3082`、i8sqrt `cuda.py:2967-2975`）——
  **梯度永远按 fp32 读**。方案 A 的核心里程碑就是给这几个内核加"按 bf16 读"的分支（§3.5）。
- 梯度裁剪缩放已**融合进内核**：`grad_scale` 由调用方给，`1.0` 时逐位不变（内核注释 `cuda.py:3069-3072`；
  Python 封装参数 `grad_scale=1.0` `cuda.py:10528,10605`）。
- 优化器入口（CUDA 全显存）：`Int8AdamWGpu.step()`（`int8_adamw_gpu.py:81-116`）：
  遍历 `self.params`，只对 `p.grad is not None` 的参数组 entry：`(p._gpu, p.grad._gpu, mq/ms/vb…)`（100-104 行）。
  `Int8AdamWOffload.step()` 同构（`int8_offload.py:147-187`，168-174 行组 entry）。
- `T.optim.AdamW.step()` 融合路径：`ents.append((p._gpu, g._gpu, self.m[i], self.v[i]))`（`__init__.py:5429/5469`）。

### 2.4 梯度裁剪：`clip_grad_norm_` 也把梯度当 fp32 读

- 实现：`nn_ops.py:182-300`（`clip_grad_norm_`）。
  - 设备侧求平方和：`bufs.append(gpu)`，其中 `gpu = getattr(g, "_gpu", None)`（`nn_ops.py:224-233`），
    再 `rt.sumsq_multi_total_sharded(bufs)`（`nn_ops.py:243`；内核 `cuda.py:1765` `sumsq_multi_shard`，封装 `cuda.py:10835`）；
  - 物理解缩放：`rt.scale_multi_sharded(gbufs, scale)`（`nn_ops.py:289-299`）；
  - `defer_scale=True` 时**不缩放**，只返回 `(norm, scale)`，缩放交给优化器内核读梯度时乘（`nn_ops.py:271-273`）。
- 训练器：`v3_pretrain.py:2017-2033`：
  - `_defer_clip = (a.opt in ("int8gpu", "int8offload"))`（`v3_pretrain.py:1725`）；
  - `defer_scale=True` 直接 `opt.step(grad_scale=gscale)`（2033）；否则物理缩放（2026）。
  - **Note（设计相关）**：`int8sqrt` 不在 `_defer_clip` 里 ⇒ 它现在走物理缩放那趟（多一次读+写梯度）。
    方案 A 应顺手把它并入 defer（`Int8AdamWGpu.step` 本来就支持 `grad_scale`），否则 bf16 梯度还要再写个 bf16 scale 内核。
- `dist.py` 的 `world=1` 直接返回（`dist.py:1098-1099`）⇒ 单卡不碰梯度。

### 2.5 DP 归约：已有 bf16 通信路径，但梯度在显存里仍是 fp32

- `all_reduce_grads()`（`dist.py:1082-1243`）：按位置收集 `p.grad` 与长度（`dist.py:1103-1119`），
  `world=1` 返回；`TG_DP_GRAD_DTYPE != fp32` 时走低精度分支（`dist.py:1122-1126`）。
- 低精度语义（`dist.py:1430-1441` 注释）：
  `pack32=concat(p.grad)` → `pack16=cast(pack32)` → `all_reduce(pack16, bf16/fp16)` → `dequant→fp32` → `×1/world` → **覆盖写回 p.grad（仍 fp32）**。
  GPU 流水线见 `dist.py:1545-1630`（`_pack_range` 1245、`_copy_range_to_grads` 1655）。
- 实测（848.6M 参数）：fp32 通信 3.16 GiB → bf16 1.58 GiB；NCCL all-reduce 414.89→214.85 ms（0.518×）
  （`docs/DP_BF16_GRAD.md` §5.1/§5.1b）。**但参数/优化器状态永远 fp32**（同上 §1、§10 第 6 条）。
- **低精度 + 反向重叠被硬禁**：`begin_overlap()` 对 `grad_dtype != fp32` 直接返回 `None` 并打 WARN
  （`dist.py:1831-1847`；实测 gnorm ×4.6，`docs/DP_BF16_GRAD.md` §6.3）。
- 缺梯度补 0：`_set_grad(p, np.zeros(...))` 会造一份 **fp32 全尺寸 0 梯度**（`dist.py:103-125,1628-1630`）——
  与 bf16 梯度表示的兼容点（Phase 3）。
- 重叠归约的钩子假定 4 B/元素：`leaf_ready()` 用 `param_off*4` / `param_elems*4` 计算 stage 区间
  （`dp_overlap.py:502-530`，521-527）⇒ bf16 梯度下必须禁用/改造。

### 2.6 还有哪些地方读 `.grad`（必须同步改或加守卫）

| 位置 | 读法 | 方案 A 处理 |
|---|---|---|
| `nn_ops.clip_grad_norm_` | `g._gpu` 求平方和 / 物理解缩放（224-233, 278-299） | 加 bf16 求平方和变体；推荐全程 `defer_scale` |
| `int8_adamw_gpu.Int8AdamWGpu.step` | `p.grad._gpu` 组 entry（100-104） | 内核加 bf16 读分支 |
| `int8_offload.Int8AdamWOffload.step` | 同上（168-174） | 同上 |
| `__init__.py:5429-5472`（AdamW 融合路径） | `g._gpu` | 同上（`adamw_update_multi` 变体） |
| `opt_fp16mv.py:88,113,201`（Fp16MomAdamW） | `p.grad._gpu` | Phase 1 不支持，fail-closed |
| `dist.py:1082-1243 / 1545-1630` | `p.grad` → pack32 | Phase 3 原生 bf16 pack（顺带省 cast 与 384 MiB 缓冲） |
| `dp_overlap.py:502-530` | 固定 4 B/元素 | 与低精度同策略：WARN + 自动退回非重叠 |
| `v3_pretrain.py:2002-2004, 2011-2016` | 诊断 `q.grad._gpu.n*4`、`_dump_grad_norms` | 诊断改成读 `nbytes`/`_grad_raw`；默认路径不开 |
| 内部检查点嵌套反向 `v3_train_cli.py:737-792,795-831`、`v3_csa.py:810-881` | 临时叶子 `x.grad._gpu`（**不是模型参数**） | **不转换**（只登记优化器参数），此处保持 fp32，代码不动 |
| `zero.py:332`、`dist_p2p.py:191-209`（未接 trainer / 未验证） | `p.grad = val` / `.grad._gpu.ptr` | 不接；`--zero`/P2P 不在本设计范围，加显式拒绝 |

---

## 3. 方案 A：梯度 bf16 存储（反向仍 fp32 计算，落到 `.grad` 时转 bf16）

### 3.1 目标与净收益（先给结论）

- 字节账：`11.0625 → 9.0625 B/参数`（m8v16）；叠加现有 `--opt int8sqrt`：`8.125 B/参数`。
  实测斜率口径：**11.16 → 9.16**（省 **2.0 B/参数 ≈ −18%**）；int8sqrt 组合 **8.22**（省 **−26%**）。
- 等效能力【推算，锚定实测】：

| 配置（实测点） | 现峰值 | A 后（推算） | Δ |
|---|---:|---:|---:|
| 3.13B / 53L / int8 | 35.39 GiB | **29.56 GiB** | −5.83 |
| 3.32B / 48L / m8v16 | 35.74 GiB | **29.56 GiB** | −6.18 |
| 3.32B / 48L / int8sqrt | 32.76 GiB | **26.58 GiB** | −6.18 |
| 5.07B / 46L / int8offload | 38.61 GiB | **29.17 GiB** | −9.44 |
| 5.07B / 46L / A+状态回 GPU（4+2+2.125） | — | **≈39.3 GiB**（30.4 GB 权重梯度 + 10.8 GB 状态 + ~0.9 GiB 激活） | 与 offload 同量级但不用 PCIe |
| 单卡 48GB 理论上限（按线性律外推） | ~3.9B（全口径 11.16） | m8v16 **≈5.4B**；int8sqrt **≈6.0B**；A+int8offload **≈7–8B（激活增长未计，保守 6.5–7B）** | 【待验证】 |

> 说明：以上 Δ 都是"2 B/参数 × 参数量"的算术外推，不是新测量。验收时必须实测 `pool_stats()`（§6.4）。
> **锚定法与线性律外推的差别**：锚定法是"实测峰值 − 2 B/参数"，只依赖"梯度占 4 B/参数"这一结构事实，不依赖截距；
> 而线性律（`1.25 + 10.39·P`）的截距是 30 步统计口径，直接外推绝对值可能与具体配置的实测差 1–2 GiB
> （不同配置的激活性差异）。**验收以实测为准，表格里的绝对值只作预期量级。**

### 3.2 设计（表示 / 开关 / 转换点 / 守卫）

#### 3.2.1 表示：复用 `_bf16_store`，新增"不扩张访问器"

推荐表示（最小改动、复用已测 bf16 往返链路）：

- 叶子转换后，`p.grad` 仍是一个 `Tensor`，但：
  - `g._bf16_store = rt.cast_f32_to_bf16_flat(g_fp32_buf)`（`cuda.py:9051-9070`，生成 uint16 `GpuBuf`）；
  - `g._gpu_raw = None`；`g._bf16_shape = shape`；**`g._lazy_shape = shape`**（否则 `Tensor.shape` 会走 `_gpu` 触发扩张）；
  - `g._grad_bf16 = True`（新增：用 `_bf16_store` 非空 + 一个"叶子梯度"标记即可区分激活压缩）。
- 新增不扩张访问器（所有内核消费者用它）：
  `Tensor._grad_raw()` → `(buf, is_bf16)`：`is_bf16=True` 返回 `self._bf16_store`（uint16），否则 `self._gpu_raw`。
  - `_gpu` 属性（`__init__.py:1222-1236`）保持现状 = **扩张**，作为"正确但费内存"的兜底；
    严格模式 `TG_STRICT_GRAD_BF16=1` 下，若 bf16 梯度被 `_gpu` 扩张则直接抛错（暴露漏改消费者）。
- 复用 `compact_bf16()`（`__init__.py:1238-1258`）做"cast + 释放 fp32"；新增一个 `cast` 计数/`empty` 计数便于验收。

#### 3.2.2 登记：显式标记"哪些叶子要转 bf16"

因为 V3 参数不是 `Parameter`（§2.1），用显式 API：

- `T.mark_grad_bf16(params, dtype="bf16")` / `T.grad_store(dtype)`：在内部维护 `_GRAD_BF16_IDS: set[int]`（按 `id()`，与 `params_of` 去重口径一致）。
- 训练器在优化器建好、参数列表确定后调用（`v3_pretrain.py:1629-1631` 之后、`1645` 优化器构造处），
  只登记 `params` 列表里的对象；**内部检查点的临时叶子不登记**（`v3_train_cli.py:737-831`、`v3_csa.py:810-881` 因此完全不受影响）。
- 该登记必须**每步保持**（不随 `zero_grad` 清空）；`mark_grad_bf16` 返回句柄可查询。

#### 3.2.3 转换点：叶子在反向中被访问、`.grad` 写完的那一行

`__init__.py:1423-1429` 的 CUDA 叶子分支改为：

```
if node._backward is None:                     # 叶子
    if id(node) in _GRAD_BF16_IDS and g is a GpuBuf and node.grad is None:
        gg = Tensor._from_gpu(g, requires_grad=False)   # 挂上 fp32
        gg.compact_bf16()                               # fp32 → bf16，释放 fp32
        gg._lazy_shape = tuple(gg._bf16_shape)          # 防 shape 扩张
        node.grad = gg
        grads.pop(id(node), None)      # ★ 必须：dict 还引用着那块 fp32，不 pop 峰值一分不降
    else:
        <原逻辑：首份挂上 / 已存在则 rt.add>
```

- **`grads.pop` 是硬要求**：`grads` dict 在 `_backward_cuda` 内一直活到反向结束（`__init__.py:1409` 建、1441 只对非叶子 pop）。
  不 pop 的话 fp32 缓冲仍被引用，`peak_live` 不降（这是最容易"做完没效果"的坑）。
- 转换时 g 是 GEMM 输出缓冲（非 `_lazy_T`）；若意外 `_lazy_T` 非空，先物化再转（`_gpu` setter/`_materialize_inplace` 已是现成路径）。
- `.grad` 已存在（同一叶子第二次 backward、或梯度累积）：**Phase 2 fail-closed**，明确报错
  （消息示意：`bf16 梯度存储不支持跨 backward 累加；请每步 zero_grad，或关闭 --grad-store bf16`）。
  训练循环每步 `opt.zero_grad()`（`v3_pretrain.py:1924`）⇒ 生产路径不会走到。
- CPU 张量 / 非 CUDA 环境：登记时直接拒绝。

#### 3.2.4 内核侧：把 `float* g` 变成"fp32 或 bf16 二选一"

对 §2.3 的 4 个融合内核（`adamw_update_multi`、`adamw_multi_m8v16`、`adamw_multi_i8sqrt`、`adamw_multi_int8`）
各加一个**尾部 `int grad_bf16` 参数**（老调用方传 `0`，分支恒假 ⇒ **逐位不变**，这是默认路径零行为变化的保证）：

```
/* 内核内唯一读梯度处 */
float gi;
if (grad_bf16) {
    unsigned int u = (unsigned int)(((const unsigned short*)g)[i]) << 16;
    gi = __uint_as_float(u) * grad_scale;
} else {
    gi = g[i] * grad_scale;
}
```

- 指针数组 `gs` 的元素本来就是 `unsigned long long` 的**裸地址**（`cuda.py:10555-10561`（int8 封装）、`10626-10632`（m8v16 封装）、`10085-10088`（fp32 AdamW 封装）），
  所以 **bf16 缓冲的指针可以直接塞进同一个 `gs` 槽**，不需要新指针数组。
- Python 封装加 `grad_bf16=False` kw，透传给 `launch`；表缓存 key 不必改（同一批缓冲 id + 标志位在 launch 参数里）。
- `clip_grad_norm_`：加 bf16 变体 `sumsq_multi_shard16`（照 `cuda.py:1765-1795` 复制，元素改成 `__uint_as_float(((unsigned)src[i])<<16)`），
  Python 侧 `sumsq_multi_total_sharded(bufs, bf16=None)`；**并优先把 `--opt int8sqrt` 纳入 `_defer_clip`**
  （`v3_pretrain.py:1725`），这样裁剪阶段完全不需要写梯度，只读一遍 bf16（2 B/参数）。
- 若某优化器暂不支持（`fp16mom`/`muon`/`adafactor`/纯 CPU `int8`）：训练器启动时**明确拒绝**
  （`--grad-store bf16` 与这些 `--opt` 组合直接 `SystemExit`，不静默退化）。

#### 3.2.5 opt-in 开关

| 层 | 名字 | 默认 | 说明 |
|---|---|---|---|
| CLI | `--grad-store {fp32,bf16}` | `fp32` | 训练器唯一入口 |
| 环境 | `TG_GRAD_STORE=bf16` | 空 | `v3_pretrain`/bench 都用它做 A/B（不改调用方代码） |
| API | `T.grad_store("bf16")` + `T.mark_grad_bf16(params)` | `fp32` | 给 bench/自定义训练循环 |
| 严格 | `TG_STRICT_GRAD_BF16=1` | 关 | 意外 `_gpu` 扩张即抛错（开发/验收用） |

#### 3.2.6 失败关闭（fail-closed）矩阵（Phase 2 必须全部显式报错，不许静默）

1. `world > 1`（`TGAI_DP_WORLD`/`--dp > 1`）→ Phase 2 拒绝；Phase 3 完成 DP 后放开。
2. `TG_DP_OVERLAP=1` → 拒绝或自动退回不重叠（照 `dist.py:1831-1847` 已有 WARN 模式）。
3. `--opt` 不在 `{adamw, int8gpu, int8sqrt, int8offload}` → 拒绝。
4. `TG_DP_GRAD_EF=1`（残差反馈）→ 拒绝（它需要 fp32 影子 + 打包结算，语义冲突）。
5. 使用 `GradScaler`（`amp_api.py:254-258` 会覆写 `p.grad` 为 fp32）→ 拒绝。
6. CPU 模型 / CPU 梯度 → 拒绝。
7. 同一叶子一次反向里被写两次（理论上不该发生；DP 重叠有同类守卫 `dp_overlap.py:509-520`）→ 报错。

### 3.3 为什么必须"叶子完成即转换"：三种时机的峰值对比

前提事实：**ORV 的峰值出现在 `backward()` 刚结束那一刻**（`zero.py:54-55`、`zero.py:1029` 明确写"此时所有梯度都已存在"；
`AUDIT_ORV_3B_20261203.md` 的线性律也来自 `pool_peak_live`，截距仅 1.25 GiB ⇒ 激活在 grad-ckpt 下很小，峰值由每参数线性项决定）。
⇒ **任何在 `backward()` 返回之后做的转换，都不会降低峰值**，只会降低"两步之间"的稳态（而那并不是 OOM 点）。

| 时机 | 峰值是否降 | 数值影响 | 额外开销 | 判定 |
|---|---|---|---|---|
| **叶子完成即转换（推荐）** | **降 2.0 B/参数**（转换发生在反向内部，结束时刻全部是 bf16；期间 fp32 累加器随叶子完成逐个释放） | 单次 bf16 往返（≤2^-9 相对） | 每个参数 1 次 cast 内核（~109–321 次发射/步） | ✅ |
| 逐贡献转换（每份 `_acc` 贡献都先转 bf16 再累加） | 峰值**几乎不再多降**（结束时刻同样是 2 B/参数；只是反向中途 fp32 累加器更早消失） | **明显变差**：bf16 累加误差随贡献数 √n 增长，小贡献可能被大累加值吃掉；需要 bf16 add 内核/stochastic rounding | 2 个内核/贡献 | ❌ |
| backward 返回后统一转换（后置） | **不降**（峰值已在转换前发生） | 单次往返 | 1 次 cast/参数 | ❌（只在"想先拿到稳态收益、不追求峰值"时才有意义） |

补充量化（峰值论证）：

- 当前：峰值时梯度 = 4.0 B/参数（`grads` dict 中全部叶子 fp32 + `.grad` 引用同一块）；
- A 后：反向过程中 `4·U + 2·F`（U=未完成叶子、F=已完成叶子）。因为节点的消费者在反向序里排在它前面，
  叶子"最后一份贡献到达"与"叶子被访问转换"之间只隔同类叶子的邻居节点（图结构决定，**需实测确认窗口宽度**）
  ⇒ 预期峰值 ≈ **2.0 B/参数 + 单叶子 cast 瞬时**；建议 P2 用 `pool_dump_live()`（`cuda.py:5337` 附近）抽查反向中途的梯度占用形态；
- 单叶子 cast 瞬时：最大叶子（embedding/head，96k×1024 ≈ 98.3M 参数）需要 fp32(393 MB)+bf16(197 MB) 同时存在，
  即峰值比理想值多 ~197 MB（3B 的 0.18 GiB）。**可选优化**：分块 cast（例如 64 MiB 一块）把瞬时压到 <128 MB；
  Phase 2 先用整块（简单），验收时若比预期高 ~0.2 GiB 再上分块。
- 反向过程中"已释放的中间梯度"不受影响：中间节点本来就在 `__init__.py:1441` 被 pop。

### 3.4 tied embedding / 多贡献张量 / 缺梯度

| 情形 | 现状 | A 后 |
|---|---|---|
| **tied embedding**（`P["head"] is P["emb"]`） | `params_of()` 按 `id()` 去重（`v3_train_cli.py:417-420`），优化器只更新一次 | 同一 `Tensor` 同时收到 embedding 查表与 head GEMM 两份贡献，`_acc` 就地累加（`__init__.py:2253-2267`）；**只在叶子访问时转换一次**，不会重复转/加 |
| 多贡献张量（bias 多处用、MoE gate、AttnRes 伪查询） | `_acc` 首份挂缓冲、后续 `add_` 就地 | 同上：反向中保持 fp32，叶子完成时一次转换 |
| 缺梯度（MoE 未路由专家、冻结参数） | 不写 `.grad`，优化器跳过 | 同样不转换、不分配 bf16 缓冲（保持稀疏收益） |
| 一次反向写两次 `.grad` | `rt.add` 新缓冲（`__init__.py:1429`） | Phase 2 fail-closed（§3.2.3）；Phase 3 视 DP 需求再定 |
| 内部检查点临时叶子 | `x.grad` 是 fp32，`_acc` 回传后置 None（`v3_train_cli.py:783-786,823-827`、`v3_csa.py:871-878`） | **不受影响**（不在登记集合里），零改动 |

### 3.5 改动清单（文件:行）

| # | 文件 | 改动 | 依据行 |
|---|---|---|---|
| 1 | `python/tgai_go/train/__init__.py` | `Tensor` 增加 `_grad_bf16` 标记（槽位 712-713）；新 API `grad_store()/mark_grad_bf16()`；`_grad_raw()` 访问器；叶子转换+`grads.pop`（1423-1429 分支）；CPU 分支拒绝（860-887）；shape 用 `_lazy_shape` 防扩张（1222-1236） | 1423-1429、2253-2267、1222-1258 |
| 2 | `python/tgai_go/train/cuda.py` | 4 个 AdamW 内核加 `grad_bf16` 尾参（`adamw_update_multi` 1395 / `adamw_multi_int8` 2839 / `adamw_multi_i8sqrt` 2938 / `adamw_multi_m8v16` 3047）+ 对应 Python 封装加 kw（10064/10528/10605）；新增 bf16 求和内核（照 `sumsq_multi_shard` 1765）+ 封装（10835）；复用 `cast_f32_to_bf16_flat`（9051） | 1395、2839、2938、3047、1765、9051、10835 |
| 3 | `python/tgai_go/train/nn_ops.py` | `clip_grad_norm_` 支持 bf16 buffer 求和（224-243）与 defer 优先（271-273）；CPU 路径不变 | 182-300 |
| 4 | `python/tgai_go/train/int8_adamw_gpu.py` | `step()` 组 entry 时给 `grad_bf16` 标志（81-116） | 81-116 |
| 5 | `python/tgai_go/train/int8_offload.py` | 同上（147-187） | 147-187 |
| 6 | `python/tgai_go/train/__init__.py`（AdamW） | 融合路径传 `grad_bf16`（ents 5469） | 5408-5497 |
| 7 | `python/tgai_go/train/v3_pretrain.py` | 新 `--grad-store`；构造优化器后 `mark_grad_bf16(params)`；`_defer_clip` 并入 `int8sqrt`（1725）；诊断改 `nbytes`（2002-2004、2015）；fail-closed 校验 | 1725、2017-2033 |
| 8 | `python/tgai_go/train/dist.py` | **Phase 3**：`all_reduce_grads` bf16 原生 pack（1122-1126、1545-1630）；缺梯度 bf16 零填（103-125、1628-1630）；overlap 守卫（1831-1847） | 同左 |
| 9 | `python/tgai_go/train/dp_overlap.py` | Phase 3：4 B/元素假设（521-527）改为拒绝或按 bf16 重算 | 502-530 |
| 10 | `bench/parity/loss_curve_parity.py` | 加 2 行调用 `T.mark_grad_bf16(params)`（env 门控） | 100、110-129 |
| 11 | `tests/test_grad_bf16_store.py`（新） | 表示/登记/守卫/逐位测试；GPU 门控 | — |

### 3.6 显存净收益与步时代价

- 净收益：**−2.0 B/参数**（上表 §3.1）；这是"稳定、可预测、与参数量线性"的唯一新杠杆。
- 步时代价【推算】：
  - cast 内核：每个参数 1 次（~109–321 次发射/步；发射地板 11.7 µs ⇒ **1.3–3.8 ms**，
    `v3_pretrain.py:1742-1745` 记录过 985 次 cast = 11.6 ms 的实测）；
  - cast 带宽：读 4 B + 写 2 B = 6 B/参数（3.13B ≈ 18.8 GB，4090 HBM ~1 TB/s ⇒ ~19 ms）；
  - 省回：优化器读梯度 4→2 B/参数（−6.3 GB ≈ −6 ms）+ 裁剪读 4→2 B/参数（若 defer，−6.3 GB ≈ −6 ms）；
  - **合计 ≈ +7–15 ms/步**（3B 步时 1.1–1.2 s ⇒ **+0.6~1.4%**）。验收门槛：步时回归 **≤3%**。
- 主机开销：登记集合按 `id()`，每叶子一次 set 查找（Python 开销可忽略；热路径在 CUDA 内核里）。

### 3.7 数值风险与上界

- bf16 单次 RTNE 往返相对误差上界 **2^-9 ≈ 1.95e-3**（实测 1.954e-03：`__init__.py:2215`、`cuda.py:9024-9031`）。
  每个梯度元素**每步只被量化一次**（不是每个贡献，也不是激活链路的多级往返）。
- 对 AdamW 的影响：
  - m 是 g 的 EMA ⇒ 量化噪声被 EMA 平滑；v 是 g² 的 EMA ⇒ 二阶量偏差 ~(2^-9)²（可忽略）；
  - 更新量 `m̂/(√v̂+ε)` 对 g 的**整体缩放近似不变**，逐元素随机舍入近似零均值 ⇒ 期望偏差 ~1e-3 相对、无系统性漂移；
  - **gnorm** 由 bf16 梯度平方和算：随机舍入下相对偏差期望 ~2^-9/√N（1.7B 参数 ⇒ 1e-7 量级），最坏相关情形 ≤2^-9（0.2%）。
- 与 **int8sqrt** 叠加（双有损）：int8sqrt 自身 40 步 loss 最大偏 3.38e-2、gnorm 平均偏 2.55%
  （`docs/measurements/INT8SQRT_20261204.md:58-71`），bf16 梯度的贡献应远小于它；验收按"不显著劣化 int8sqrt 基线"判定（§6.3）。
- 与 `--amp gemm`（fp16 GEMM）叠加：梯度仍在 fp32 计算，仅落盘量化，互不冲突。
- 不做（也不建议）：把 bf16 梯度用于 `GradScaler`/fp16 通信 EF/跨 backward 累积（见 fail-closed 矩阵）。
- 对比"更激进的量化"：见 §5（fp8/int8 梯度）——bf16 是本设计选择的风险/收益平衡点。

### 3.8 工作量 / 风险等级

- **P1 内核**：1–1.5 人日（4+1 个内核变体 + 逐位测试），风险 **低-中**（默认参数 0 ⇒ 现有路径逐位不变）。
- **P2 核心+接线+验收**：1.5–2 人日，风险 **中-高**（autograd 叶子分支是全引擎最热的代码之一；
  三条硬坑：grads.pop、不扩张访问器、临时叶子不转换）。
- **P3 DP**（可选/多卡前必做）：1.5–2 人日，风险 **中**（可完全照 `docs/DP_BF16_GRAD.md` §6.2 的逐位协议复刻）。
- 总 **4.5–6 人日**，一个人可完成；每阶段独立可回退（见 §6.2）。

---

## 4. 方案 B：bf16 权重 + fp32 master（为什么通常不省，以及 master-offload 的代价）

### 4.1 字节账（先算清楚）

| 形态 | GPU 侧权重 | GPU 侧 master | GPU 侧梯度 | 合计（不含优化器状态） | vs 现状 8 B |
|---|---:|---:|---:|---:|---:|
| 现状 fp32 | 4 | — | 4 | **8** | — |
| **B1：bf16 工作权重 + fp32 master（都在 GPU）** | 2 | 4 | 2（bf16 梯度） | **8** | **0（白忙）** |
| B1'：同上但梯度仍 fp32 | 2 | 4 | 4 | 10 | **+2（更差）** |
| **B2：bf16 权重在 GPU，fp32 master 在主机** | 2 | 0（主机 4） | 2（bf16） | **4** | **−4（真省）** |
| B3：只有 bf16 权重、无 master | 2 | — | 2 | 4 | −4，但**训练不可行**（见 §4.2） |

即：**"bf16 权重 + fp32 master"这个标准混合精度配方，在单卡显存账上是 2+4=6 > 4，本身是亏的；
把梯度也压到 bf16 后总和 8 B = 现状**。它只在"master 放主机（B2）"时才真省，而 B2 的代价见 §4.4。

### 4.2 为什么"没有 fp32 master"不可行（数值论证）

- bf16 的机器精度 ULP（相对）= **2^-8 ≈ 3.9e-3**；AdamW 单步更新量 |Δw| ≈ lr·|û| ≈ lr（|û|~1，`v3_pretrain` 默认 lr=1e-3 量级）。
- 训练中后期 |w| ~ 0.1–1 ⇒ bf16 绝对 ULP = |w|·2^-8：|w|=0.25 时 9.8e-4，|w|=1 时 3.9e-3。
  ⇒ **单步更新 ≈ 0.25–1 个 ULP**：更新会被舍入成 0 或 1 ULP，等效学习率被量化到 ULP 网格（部分元素整步不更新）。
  这是所有 bf16 训练都必须保留 fp32 master 的原因（领域共识，不是本仓库实测；本仓库的同类实证是
  `--opt-state fp16` 让二阶动量下溢导致 loss 发散：`v3_pretrain.py:1696-1700`）。
- 结论：**B3 不可行**；B1 必须保留 master，于是回到 §4.1 的"零收益"。

### 4.3 ORV 现状：B 的改造面比 A 大得多

- 引擎**所有张量运算都按 float32 存/算**：`Tensor.dtype` 恒 float32（`__init__.py:811-814`），
  `DType` 注释"浮点运算仍一律存成 float32"（`__init__.py:404-405`）；V27Trainer 对 `param_dtype='fp16'` 直接拒绝
  （`v27_train.py:41-57`："本引擎张量统一 float32，低精度只在 GEMM 内部"）。
- ORV 有 **bf16 GEMM 内核**（`cuda.py:9072` `_sgemm_bf16`；阈值 `cuda.py:157-162`；影子 `cuda.py:8982-9052`），
  但它现在的用法是"**fp32 权重现场 cast 成 bf16 输入**"（`_cast_flat_ptr_bf16`，`cuda.py:8993-9020`），
  **不能直接吃 bf16 存储的权重**。B1/B2 需要新增"权重常驻 bf16、GEMM 直接读 bf16"的路径。
- 训练器明确固定 fp16 且忽略 `TG_BF16`：`Int8AdamWGpu.step()` 没接 `_bf16_step_boundary()`，
  直接开 bf16 会用上一步的影子权重、**梯度静默错**（`v3_pretrain.py:1758-1774`）。B 必须先把这条链接上。
- 一旦权重是 bf16：所有读权重的算子（RMSNorm γ、RoPE 表、head、MoE gate、AttnRes 伪查询）都要么保持 fp32（另存一份 ⇒ 又是 +B），
  要么全部改 bf16 读路径；loss/logits 的数值精度会从当前 parity 的 **7e-6 相对差**掉到 bf16 权重量级
  （≈2^-9 ≈ 2e-3 相对），**现有 parity 验收口径（§6.3）全部作废**，必须重建容差。
- ⇒ B 的工程量（BF16 权重 GEMM 路径 + 全算子 bf16 读 + master 更新/回写 + 影子失效接线 + 新 parity 基准）
  远大于 A 的"内核加分支 + 叶子转换"；A 只需动梯度这一条数据流。

### 4.4 B2（master-offload）的代价估算

- 每步 PCIe 流量：**梯度下主机 2 B/参数（bf16）+ 更新后 bf16 权重上 GPU 2 B/参数 = 4 B/参数**
  （fp32 master 的主机内读写不占 PCIe；若主机侧也需要 GPU 侧算 Adam 统计，则另加，这里按主机优化器算）。
- 锚定实测：现有 `int8offload` 每步 2×2.125 = **4.25 B/参数** PCIe（`int8_offload.py:19`），5.07B 时 ≈**21 GB/步**，
  pinned 实测 **>20 GB/s**（`docs/measurements/bench_5b_4090_offload.md:42`），5B 步时 1.89 s（同文:36）。
  ⇒ B2 的 4 B/参数 ≈ 5B × 4 = 20.3 GB/步 ≈ **+1.0 s/步**（按 20 GB/s），与"现有 int8offload 的开销"同量级。
- 收益对比：
  - B2 在 GPU 上省 **2 B/参数**（权重 4→2），但需要新 GEMM 路径 + 精度基准重建；
  - 现有 `int8offload` 在 GPU 上省 **2.125 B/参数**（状态 3.06→~0，只剩 chunk 共享缓冲），
    **数值已逐位对拍、代码已存在、每步 PCIe 与 B2 相同**；
  - ⇒ **B2 被现有 `--opt int8offload` 严格支配**（同样 PCIe、省得更多、精度风险更小、无需改 GEMM）。
- 若 A 已落地，5B 的字节账为 `4(权重)+2(梯度)+2.125(状态)=8.125`；A+int8offload 为 GPU `6 B/参数`+主机状态
  ⇒ 已经能到 ~7B 级，**更没有必要做 B2**。

### 4.5 判定

**方案 B 不做**（三个理由）：
1. B1（master 在 GPU）显存收益为 0，且多一份 master 还多占 2 B/参数（若梯度不降）；
2. B3（无 master）被 ULP 论证否决（更新量 < 1 ULP，训练停滞/退化）；
3. B2（master 在主机）开销 ≈ +1 s/步@5B，收益 2 B/参数，**被现有 int8offload 严格支配**；且会摧毁当前 parity 基线。

---

## 5. 方案 C：其它"每参数字节"杠杆（逐项判定）

| 杠杆 | 字节/参数（现值 → 改后） | 显存净收益 | 数值风险 | 工作量 | 判定 |
|---|---|---|---:|---:|---|
| `--opt int8sqrt`（已做） | 3.0625 → **2.125** | −0.94 B/参数（3.32B 实测 −2.98 GiB） | 有损：40 步 loss 偏 3.38e-2、gnorm 2.55%（已对拍） | 0（已有） | ✅ 已有，作为"内存优先档"与 A 组合 |
| `--opt int8offload`（已做） | GPU 状态 ~0，主机 2.125 | −2.125 B/参数 GPU | 与 int8gpu int8 逐位一致 | 0（已有） | ✅ 已有，A 之后用于 >5B |
| **A：bf16 梯度** | 4 → **2** | **−2.0 B/参数** | 单次 bf16 往返 ≤2^-9（远小于 int8sqrt） | 4.5–6 人日 | ✅ **本设计推荐** |
| fp16 梯度 | 4 → 2 | 同 A | **更差**：动态范围小（最小正规 6.1e-5、max 65504），无 loss scaling 机制；ORV 无 fp16 存储先例（`--opt-state fp16` 历史炸过） | 同 A | ❌ 用 bf16 即可，没有理由选 fp16 |
| int8 梯度（+逐块 scale） | 4 → 1.125 | −2.875 B/参数 | 1–3% 相对误差/步 + 需要 block scale/新内核；与 int8sqrt 双有损叠加未验证 | 3–4 人日 + 验证 | ⏸ 研究项（不做） |
| fp8 梯度（E4M3 + 逐块 scale） | 4 → ~1.06 | −2.94 B/参数 | 精度 ~6%（2^-3），必须 per-block scaling；ORV 无 fp8 dtype/内核/缩放链路 | 5+ 人日 | ⏸ 研究项（不做，风险/收益不匹配） |
| 优化器 `block=256`（int8sqrt 的 scale 变稀） | 2.125 → 2.031 | −0.094 B/参数（3B ≈ −0.28 GiB） | 每块动态范围变差（量化误差更大），int8sqrt 已是有损档 | 0.5 人日 | ❌ 收益太小，风险不值 |
| bf16 权重 | 见 §4 | 0（master 在 GPU） | 破坏 parity | 6–10 人日 | ❌（§4） |
| ZeRO-1/2（`zero.py` 已存在但未接 trainer） | 单卡 0 | **单卡不变**；多卡按 rank 除 | 峰值不降（`zero.py:54-55,1029`：峰值在 backward 刚结束、梯度还是全量）；分片改变归约顺序，需逐位验收 | 大（+ 多卡未验证） | ❌ 本任务（单卡）不做；A 落地后另议 |
| DP bf16 通信（已有 `TG_DP_GRAD_DTYPE=bf16`） | 通信字节减半（不是显存每参数项） | 多卡通信 −50% | 已逐位对拍（非重叠路径）；与重叠组合被禁 | 0（已有） | ✅ 已有；A 的 Phase 3 可让它**原生读 bf16**（省 pack32/cast，顺带少 384 MiB 峰值） |
| `--bf16-act`（激活 bf16，已做） | 非每参数项 | 激活减半（部分算子） | 20 步 loss 偏 −0.027%，代价 +0.3 s/步 | 0（已有） | ✅ 已有；不属于本设计的每参数杠杆 |
| 梯度检查点 | 非每参数项 | 激活大幅降（已默认用于大模型） | 无（已修语义） | 0 | ✅ 已有 |
| 梯度 int8 归约（DP）/ZeRO-2 分桶 | 多卡项 | 单卡 0 | 改变归约顺序 | 大 | ❌ 超出本设计 |

**C 的结论**：A 之后，**每参数硬项只剩"权重 4 B"**；再往下必须动权重（方案 B 的坑）或动多卡分片。
所以 A 是"单卡每参数杠杆"的最后一根大杠杆，收益可预测（线性 −2 B/参数），风险可控（单次量化 + 完整回退开关）。

---

## 6. 推荐路径与分阶段实施

### 6.1 推荐结论

**推荐 A（梯度 bf16 存储），并以"不损失现有数值基线"为前提；B 不做；C 只保留已有的 int8sqrt/int8offload/bf16-act。**

- 单卡 4090 48GB 的落地组合：
  - 默认档：`--opt int8gpu(m8v16) --grad-store bf16` → **9.16 B/参数**，3B ≈ 29.6 GiB（推算）；
  - 内存优先档：`--opt int8sqrt --allow-lossy-int8 --grad-store bf16` → **8.22 B/参数**，3B(48L) ≈ 26.6 GiB（推算）；
  - 5B 档：`--opt int8offload --grad-store bf16` → GPU ≈29.2 GiB（推算），每步仍有 ≈21 GB PCIe。
- 明确**不把 bf16 梯度设为默认**：它是量化有损路径（虽远小于 int8sqrt），引擎默认路径必须逐位不变。

### 6.2 分阶段计划（每阶段可独立验证/回退）

| 阶段 | 内容 | 改动面 | 验证门（必须全过） | 回退 | 估时 |
|---|---|---|---|---|---|
| **P0 基线** | 不改代码。在 4090 48GB 机器上采基线：① `bench/parity/loss_curve_parity.py` 20 步 JSON（两种架构）；② `v3_pretrain` 24L=1.71B int8sqrt 40/100 步 loss/gnorm；③ `pool_stats()` 峰值（3.13B/3.32B/5.07B 配置） | 0 | 基线与仓库已有记录一致（§1 的实测点 ±1%） | — | 0.5 人日 |
| **P1 内核层（默认关）** | 4 个 AdamW 内核 + 1 个 sumsq 内核加 bf16 读分支；Python 封装加 `grad_bf16=False`；新增 `tests/test_grad_bf16_store.py` 的内核级用例 | `cuda.py`、`nn_ops.py`（求和封装） | ① `grad_bf16=False` 时与旧内核**逐位相同**（固定张量对拍）；② 喂"bf16 可精确表示"的梯度，bf16 分支与 fp32 分支**逐位相同**；③ 一般梯度下拟合误差 ≤2^-8 上界；④ 全量 `pytest tests -q` 不回归 | 单 commit revert（默认参数 0 无人调用） | 1–1.5 人日 |
| **P2 核心+接线+验收** | `Tensor._grad_bf16` 表示/`_grad_raw()`/`mark_grad_bf16()`；`_backward_cuda` 叶子转换+`grads.pop`；5 个消费者改造（clip/3 优化器/诊断）；`v3_pretrain --grad-store bf16` + `_defer_clip` 并入 int8sqrt；fail-closed 矩阵 | `__init__.py`、`int8_adamw_gpu.py`、`int8_offload.py`、`v3_pretrain.py`、bench 2 行 | 见 §6.3 全部 + §6.4 显存门 | 开关默认关 ⇒ 不启用即零行为变化；P2 独立 commit | 1.5–2 人日 |
| **P3 DP（可选；多卡使用前必做）** | `dist.all_reduce_grads` 原生 bf16 pack（跳过 pack32/cast）、缺梯度 bf16 零填、`begin_overlap` 对 bf16 梯度自动退回不重叠；`dp_overlap` 4B 假设改为拒绝 | `dist.py`、`dp_overlap.py` | ① 2-rank 逐位协议（照 `docs/DP_BF16_GRAD.md` §6.2：同已知梯度，归约结果 == 量化期望，maxdiff=0）；② 20 步两 rank gnorm 逐位相同（现有 DP 判据）；③ 单卡 `world=1` 逐位不变 | flag 关闭 + world=1 不使用该路径 | 1.5–2 人日 |
| **P4 文档/发布** | `docs/measurements/GRAD_BF16_*.md`、CHANGELOG、README/CLI 帮助；明确"opt-in、有损、验收数据" | 文档 | 文档数字全部来自 P2/P3 实测 JSON，不写推算值 | — | 0.5 人日 |

> 总 **4.5–6 人日**。硬约束：P1 不得改任何现有调用方的数值行为；P2 的 `_backward_cuda` 修改必须放在显式登记分支里，
> 未登记张量走原路径（逐位不变）。

### 6.3 与 `bench/parity/loss_curve_parity.py` 的验证协议（20 步 loss/gnorm 容差）

#### 6.3.1 工具与用法（不改它就是 baseline）

- 工具：`bench/parity/loss_curve_parity.py`（309 行）。
  - 同一份 PyT 初始化权重灌入 ORV、同一批 token，两侧各走 `forward→CE→backward→AdamW.step()` 逐 step 记录
    （文件头 2-13 行；`orv_step` 110-129；`torch_step` 132-150）。
  - ORV 侧优化器是 **`T.optim.AdamW`**（184-185）——正好用来**隔离梯度量化**（不掺 int8 状态误差）。
  - 20 步循环 255-279；JSON 汇总（max/median/final 绝对/相对差、步时）283-305。
- P2 对 bench 的唯一改动（2 行，env 门控）：
  `params = CLI.params_of(P)`（100 行）之后加
  `if os.environ.get("GRAD_STORE") == "bf16": T.mark_grad_bf16(params)`。
- 复现命令（照 `docs/measurements/PARITY_ORV_VS_PYT_20261204.md:54-64` 的两种架构）：

```bash
# A0 = 现状 fp32 梯度；A1 = 加 GRAD_STORE=bf16
GRAD_STORE=bf16 PYTHONPATH=<ovl_repo> python3 loss_curve_parity.py \
  --d 512 --layers 4 --E 4 --n_q 8 --d_ff 2048 --vocab 96000 --seq 256 --steps 20 \
  --csa 1 --faithful --json-out a1_faithful.json
# 对照：不设 GRAD_STORE 跑 a0_faithful.json
# 非 AttnRes 架构：--d 512 --layers 4 --vocab 96000 --seq 256 --steps 20 --csa 1（无 --faithful）
```

#### 6.3.2 容差（A1 vs A0，同 init_seed/data_seed/`TG_DETERMINISTIC=1`）

| # | 指标 | 容差 | 依据 |
|---|---|---|---|
| V1 | **step0 loss 差** | **= 0.0（逐位）** | step0 loss 在任何更新之前计算，权重完全相同 ⇒ 梯度表示不影响前向；非 0 = 实现 bug |
| V2 | **step0 gnorm 相对差** | **≤1e-4** | bf16 量化对 ||g||² 的随机舍入影响 ≈2^-9/√N（N≫1e8 ⇒ ~1e-7）/最坏 ≤2^-9；1e-4 是给求和顺序的余量 |
| V3 | **step1..19 max |Δloss|** | **≤2e-3 绝对值**（loss≈11.6，≈1.7e-4 相对） | 量化→更新扰动 ~1e-3 相对，20 步放大有界；参照 bf16 激活存储 20 步实测 −0.027%（`__init__.py:2216`） |
| V4 | **末步 |Δloss|** | **≤1e-3** | 同上，末步不应单向漂移 |
| V5 | **逐步 gnorm 相对差**（1..19） | **≤1%（max），中位 ≤0.2%** | bf16 梯度 gnorm 期望偏差极小；1% 是防"系统性偏差"的门（若超 ⇒ 查转换点/是否漏 pop/是否双重量化） |
| V6 | **不发散** | A1 末步 loss ≤ A0 末步 + 5e-3，且 20 步内 loss 曲线同向 | 与 int8sqrt 的"长程不发散"判据一致（`INT8SQRT_20261204.md:68-69`） |
| V7 | **跨框架 parity 不劣化** | A1 vs PyT：20 步 loss 最大相对差 **≤ 现基线 ×1.2**：AttnRes 生产架构 ≤**7.0e-3**（基线 5.8e-3）、非 AttnRes ≤**1.3e-4**（基线 1.1e-4）；step0 gnorm 仍"3 位小数一致" | 基线来自 `PARITY_ORV_VS_PYT_20261204.md:18-31,45-50` |
| V8 | **确定性** | 同种子 A1 连跑两次，loss/gnorm 逐位相同 | 引擎确定性约定（`TG_DETERMINISTIC=1`） |

#### 6.3.3 生产组合验收（A + int8sqrt，按已有 int8sqrt 基线判"不劣化"）

命令：`v3_pretrain --d 1024 --layers 24 --seq 512 --opt int8sqrt --allow-lossy-int8 --grad-store bf16`，
同种子各跑 40 步 / 100 步，用 fp32 AdamW 真值对拍（照 `INT8SQRT_20261204.md:58-71` 的方法）：

| 指标 | int8sqrt 基线 | bf16 梯度 + int8sqrt 允许上限 |
|---|---:|---:|
| 40 步 loss 最大偏差 | 3.38e-2 | **≤4.0e-2（+20%）** |
| 40 步末步 loss 偏差 | 1.08e-2 | **≤1.5e-2** |
| 40 步 gnorm 平均相对偏差 | 2.55% | **≤3.2%** |
| 100 步末步 loss 偏差 | 3.7e-3 | **≤6.0e-3** |

（若超限 ⇒ 先查是否双重转换/是否 `grads.pop` 漏了/是否 int8sqrt 的 `_defer_clip` 没生效。）

#### 6.3.4 内核级硬门（P1 就要过，不需要跑训练）

1. **精确表示对拍**：构造一组梯度，其每个元素可被 bf16 精确表示 ⇒ bf16 内核与 fp32 内核输出**逐位相同**
   （这是"读路径没写错"的最强证据，覆盖 4 个优化器内核 + sumsq）。
2. **误差上界**：随机梯度下，`dequant(quant(g))` 相对误差 max ≤2^-8、典型 ≤2^-9（与已有公式一致：`cuda.py:9024-9031`）。
3. **默认关逐位不变**：`grad_bf16=False` 时，固定输入下内核输出与改动前 dump **逐位相同**。

### 6.4 显存验收协议（关键：peak_live 与物理 VRAM 要分开看）

- 工具：`pool_stats()`（`cuda.py:5311`）：
  - `peak_live_bytes`：活张量峰值（现有线性律用的口径）；
  - `peak_bytes`：**活 + 池缓存**（更接近物理占用）；
  - `occupied_bytes`/`cached_bytes`/`trims`：碎片与回收行为。
  先 `reset_peak()`（`cuda.py:5278`）再测；`TG_ALLOC_DEBUG`/`TG_LAUNCH_STATS` 只在诊断时开（有开销）。
- 期望（**peak_live**，10 步、取第 3..10 步中位数）：
  - 24L 1.71B（int8sqrt+bf16 grad）：Δ ≈ −2.0 B × 1.71e9 = −3.42 GB = **−3.19 GiB（±0.2）**；
  - 3.13B/53L int8：35.39 → **≈29.6 GiB**；
  - 3.32B/48L int8sqrt：32.76 → **≈26.6 GiB**；
  - 5.07B/46L int8offload：38.61 → **≈29.2 GiB**；
  - 断言每个登记参数 `p.grad` 是 bf16 存储（`_bf16_store.nbytes == 2*numel`，且 `p._gpu` 仍 fp32）。
- **物理 VRAM 风险（R1）**：ORV 池按**精确尺寸**缓存（`_pool_free[size]`），没有 split/merge
  （审计文档已把 split/merge 列为待办：`_review/ORV_4090_3B_BENCH_20261203.md:211`）。
  A 会新引入 2 B 类尺寸的缓冲，而 4 B 的梯度累加器在反向中被释放进缓存 ⇒
  **`peak_live` 一定下降，但 `peak_bytes`/nvidia-smi 占用可能短期不降甚至微涨**，直到池 trim。
  验收要求：nvidia-smi 测得的峰值显存下降 **≥1.5 B/参数**；若不达标：
  ① 步末 `rt.empty_cache()`（`cuda.py:5249`，仅验收/临界时用，测步时影响）；
  ② 给 bf16 梯度用**单个 per-step arena**（一次大块分配，避免 2 B 尺寸类碎块）；
  ③ 记录为已知限制（大模型临界点需重测）。
- **不要**只看 `peak_live` 就宣布省了显存——OOM 由物理占用决定。

### 6.5 回退策略

- 所有阶段默认关（`--grad-store fp32` / 不设 `TG_GRAD_STORE`）：**关闭即逐位不变**（P1 内核参数 0、P2 未登记集合为空）。
- P2 一个 commit 可整体 revert；P3 独立 commit，world=1 不受影响。
- 若 P2 验收 V1–V8 任一不过：先回到"后置转换"也不解决问题（峰值不降），应定位具体消费者，不要带病上线。
- 生产上线条件：全部验收 JSON 入库 + 文档写明"有损、opt-in、适用 `--opt` 白名单、world=1（P3 前）"。

---

## 7. 明确不建议 / 不可行（汇总）

| # | 项 | 判定 | 理由（含数值） |
|---|---|---|---|
| 1 | **B1：bf16 权重 + fp32 master 都在 GPU** | ❌ 不做 | 2+4(+2) = 8 B/参数 = 现在的权重+梯度（4+4）；**净收益 0**，还多一次全算子 bf16 读路径和精度损失 |
| 2 | **B3：bf16 权重、无 fp32 master** | ❌ 不可行 | 更新量 ≈ lr·\|û\| ≈ 1e-3；bf16 在 \|w\|=1 时 ULP≈3.9e-3 ⇒ 更新 <1 ULP，被舍入成 0/1 ULP，训练停滞 |
| 3 | **B2：fp32 master 放主机** | ❌ 不做 | 每步 2(梯度下)+2(权重上)=4 B/参数 PCIe（5B≈20 GB/步，按实测 >20 GB/s ≈+1 s/步），只省 2 B/参数；现有 `int8offload` 用**相同量级 PCIe** 省 2.125 B/参数且数值已逐位对拍 ⇒ 严格支配；还会作废现有 7e-6 级 parity 基线 |
| 4 | **fp16 梯度存储** | ❌ | 与 bf16 同为 2 B，但动态范围小（6.1e-5~65504）、无 loss scaling 机制；bf16 不差字节且更安全 |
| 5 | **fp8 梯度（E4M3 等）** | ⏸ 研究项 | 需新 dtype/内核/逐块 scale（+1/16 B）；相对精度 ~6%，与 int8sqrt 双有损叠加未验证；5+ 人日换 1 B/参数，收益/风险比差 |
| 6 | **int8 梯度 + 逐块 scale** | ⏸ 研究项 | 省 2.875 B/参数但每步 1–3% 量化噪声 + 新内核；先做 A 更划算 |
| 7 | **优化器 `block=256`** | ❌ | 只省 0.094 B/参数（3B≈0.28 GiB），量化块内动态范围变差；int8sqrt 已是有损档 |
| 8 | **后置转换（backward 后再转 bf16）** | ❌ | 峰值在 `backward()` 结束（`zero.py:54-55,1029`），之后转换**一分不省**；只降低两步之间稳态 |
| 9 | **逐贡献转换（bf16 累加）** | ❌ | 峰值不比叶子完成即转换低；bf16 累加误差随贡献数增长、小贡献被吞；需 bf16 add 内核与 stochastic rounding |
| 10 | **把 bf16 梯度设为默认** | ❌ | 有损路径；引擎默认必须逐位不变。保持 opt-in（与 int8sqrt 同一纪律） |
| 11 | **ZeRO-1/2 降低单卡峰值** | ❌（本任务） | 单卡不省；峰值在 backward 结束、梯度全量时刻（`zero.py:1029`）；且未接 trainer、多卡未验证 |
| 12 | **用 bf16 权重换取 `--amp gemm` 的 fp16 影子消失** | ❌ 因果错位 | 影子问题用 `--amp tf32` 解决（零显存，`v3_pretrain.py:1740-1747`），不需要动权重精度 |
| 13 | **只改 `clip_grad_norm_`/只改优化器，不改 autograd 叶子** | ❌ | 梯度在 `.grad` 里仍是 fp32（`__init__.py:1425`），峰值不变；必须动叶子转换点 |

---

## 8. 附录

### 8.1 核心证据索引（file:line，快照 2026-12-04 16:16）

| 主题 | 位置 |
|---|---|
| 张量槽位 / bf16 存储 / `_gpu` 扩张 / `compact_bf16` | `python/tgai_go/train/__init__.py:712-713,1222-1236,1238-1258` |
| 反向主循环 / 叶子 `.grad` 写入 / 中间梯度释放 | `python/tgai_go/train/__init__.py:1379-1451`（叶子 1423-1429，pop 1441） |
| 梯度就地累加 `_acc` | `python/tgai_go/train/__init__.py:2253-2267` |
| `Parameter` / `empty_gpu` / 流式装载 dtype | `python/tgai_go/train/__init__.py:4010,4018,4107` |
| AdamW（fp32 m/v，融合 kernel） | `python/tgai_go/train/__init__.py:5408`（class AdamW；step 5429-5497；ents 5469） |
| V3 参数是普通 Tensor / 去重 | `python/tgai_go/train/v3_train_cli.py:327,344,347,408-443` |
| 内部检查点临时叶子（不转换） | `python/tgai_go/train/v3_train_cli.py:737-792,795-831`；`v3_csa.py:810-881` |
| 优化器内核：m8v16 / i8sqrt / int8 / fp32 / fp16 | `python/tgai_go/train/cuda.py:3047,2938,2839,1395,3134` |
| 内核封装与 grad_scale | `python/tgai_go/train/cuda.py:10064,10528,10605`；`int8_adamw_gpu.py:81-116`；`int8_offload.py:147-187` |
| bf16 cast / 往返误差 / 影子 | `python/tgai_go/train/cuda.py:2379,3123,9024-9070,8993-9020`；`__init__.py:2215` |
| bf16 GEMM（存在但训练器不用） | `python/tgai_go/train/cuda.py:157-162,8982,9072`；`v3_pretrain.py:1758-1774` |
| 裁剪 | `python/tgai_go/train/nn_ops.py:182-300`；`v3_pretrain.py:1725,2017-2033` |
| DP 归约（含 bf16 通信、禁止重叠组合、零填） | `python/tgai_go/train/dist.py:1082-1126,1430-1441,1545-1630,1628-1630,1831-1847` |
| DP 重叠钩子 4B 假设 | `python/tgai_go/train/dp_overlap.py:471,502-530` |
| 峰值在 backward 结束 | `python/tgai_go/train/zero.py:54-55,1029` |
| 池统计 / 清缓存 / 尺寸类（无 split/merge） | `python/tgai_go/train/cuda.py:5249,5278,5311,5337`；`_review/ORV_4090_3B_BENCH_20261203.md:211` |
| 方案 B 的反证（引擎统一 float32） | `python/tgai_go/train/v27_train.py:41-57`；`__init__.py:404-405,811-814` |
| parity 工具 | `bench/parity/loss_curve_parity.py:100,110-129,184-187,255-305` |

### 8.2 已实测数字（引用，不再复测）

| 事实 | 数值 | 来源 |
|---|---|---|
| ORV 显存线性律 | 11.16 B/参数（1.25 + 10.39·P GiB，R²=1.00000） | `docs/measurements/scale_curve_orv_vs_pyt_20261204.md:18-26` |
| PyT 对照 | 11.49 B/参数 | 同上 |
| m8v16 状态 | 3.0625 B/参数 | `int8_adamw_gpu.py:72-75`、`INT8SQRT_20261204.md:22` |
| int8sqrt 状态 | 2.125 B/参数；3.32B/48L 峰值 32.76 GiB（m8v16 35.74） | `INT8SQRT_20261204.md:22,37-44` |
| int8sqrt 数值 | 40 步 vs fp32：loss max 3.38e-2、末步 1.08e-2、gnorm 2.55%；100 步末步 3.7e-3、gnorm 5.17% | `INT8SQRT_20261204.md:58-71` |
| 3.13B/53L int8 | 35.39 GiB / 1.207 s | `AUDIT_ORV_3B_20261203.md` 同批记录 / `ORV_4090_3B_BENCH_20261203.md:273-277` |
| 5.07B int8offload | 38.61 GiB / 1.89 s；GPU 权重+梯度 37.7 GiB；主机状态 10.03 GiB；PCIe ≈21 GB/步 | `bench_5b_4090_offload.md:30-42` |
| `--amp gemm` fp16 权重影子 | 5B +9.4 GiB（OOM）；1.5B +3 GiB | `bench_5b_4090_offload.md:23-24`；`v3_pretrain.py:1390-1394` |
| bf16 往返误差 | ≤2^-9≈1.95e-3（实测 1.954e-03） | `__init__.py:2215`、`cuda.py:9024-9031` |
| DP bf16 通信 | 3.16→1.58 GiB；414.89→214.85 ms（0.518×）；低精度+重叠被禁（gnorm ×4.6） | `docs/DP_BF16_GRAD.md` §5.1b/§6.3/§10 |
| parity 现状 | logits 相对差 ≤7e-6；step0 loss 相对差 ≤2.5e-6；20 步轨迹非 AttnRes ≤1.1e-4 / AttnRes ≤5.8e-3 | `docs/measurements/PARITY_ORV_VS_PYT_20261204.md:18-31` |

### 8.3 风险登记（按严重度）

| # | 风险 | 影响 | 缓解 |
|---|---|---|---|
| R1 | 池按精确尺寸缓存、无 split/merge ⇒ `peak_live` 降但**物理 VRAM** 可能不降甚至微涨 | 验收误判/OOM 不改善 | §6.4：同时测 `peak_bytes`/nvidia-smi；步末 `empty_cache`；bf16 arena；验收线 ≥1.5 B/参数 |
| R2 | 转换后忘记 `grads.pop(id(node))` ⇒ fp32 仍被引用，峰值不降 | 做完无效果（最难查） | P2 单测直接断言 `peak_live`；代码加注释与断言（`grads` 中不应再有该 id） |
| R3 | 漏改消费者，`g._gpu` 静默扩张成 fp32 | 局部峰值回涨且难定位 | `TG_STRICT_GRAD_BF16=1` 抛错；全仓 grep `\.grad\._gpu`（§2.6 表）；集成测试记录扩张次数=0 |
| R4 | bf16 梯度与 `fp16mom`/`muon`/`adafactor`/`GradScaler`/CPU/梯度累积组合 | 静默错数值 | fail-closed 矩阵（§3.2.6） |
| R5 | DP 零填/重叠/EF 与 bf16 不兼容 | 静默错数值（gnorm） | Phase 2 拒绝 world>1；Phase 3 按 DP_BF16_GRAD §6.2 逐位验收 |
| R6 | bf16 梯度 + int8sqrt 双有损叠加 | 长程漂移 | §6.3.3 以 int8sqrt 基线为参照的容差；超限回退 |
| R7 | 叶子 cast 的发射开销（~109–321 次/步） | 步时 +1–3% | 验收 ≤3%；可合并为一次 multi-cast 内核（后续优化） |
| R8 | 大叶子 cast 瞬时（embedding 393+197 MB） | 峰值比理想要高 ~0.2 GiB | 分块 cast（64 MiB）；先测后定 |
| R9 | 第三方插件/自定义优化器把 `.grad` 当 fp32 | 崩溃或错值 | `grad_store()` 默认关；插件文档写明"bf16 梯度下须走 `_grad_raw()`" |

### 8.4 待验证清单（P0–P2 期间要填的实测值）

1. A 后各尺寸实测 `peak_live` / `peak_bytes` / nvidia-smi 峰值（§6.4 的推算值 ±0.3 GiB 内？）。
2. A 的步时回归（cast 发射/带宽实测是否 ≤3%）。
3. `--opt int8sqrt` 纳入 `_defer_clip` 后，裁剪那趟是否真的消失（`TG_LAUNCH_STATS` 发射数）。
4. 物理 VRAM 是否达到 ≥1.5 B/参数的下降；否则 arena/trim 的效果。
5. 5.07B 在 A 后能否把 int8 状态放回 GPU（约 39.3 GiB 推算）——这是"5B 不再需要 offload PCIe"的关键验证。
6. 若要做 P3：2-rank bf16 原生归约的逐位协议结果。

---

### 附：一句话给主控

**A 是唯一"每参数 −2 B、风险可控、可完全 opt-in 回退"的方案（11.16→9.16，叠 int8sqrt →8.22）；
B 在 GPU 侧 2+4(+2)=8 B/参数零收益、无 master 不可行、master-offload 被现有 int8offload 严格支配 ⇒ 不做；
C 只剩研究项。按 P0→P4 走，P2 验收用 `bench/parity/loss_curve_parity.py` 20 步（V1–V8 容差见 §6.3），
显存验收必须同时看 `peak_live` 与物理 VRAM（§6.4）。**
