# Fusion A 设计：cat 反向多片累加 / MoE 发射三连 / GEMM 前物化转置

> 角色：ORV 性能设计（只读分析 + 设计文档；**未修改** `_tgai_orv/python/` 下任何文件；未跑 GPU）
> 代码基线：`D:\DSH-Workspace\TGAI-对话档案\_tgai_orv`，commit `46c4b24`
> **+ 工作区未提交改动**（见 §0.2）。所有行号以 **2026-12-04 16:20 前后工作区快照**为准；
> 函数名是主锚点，行号可能因并发编辑漂移。
> 实测基线：`_tgai_orv/docs/measurements/MICROBATCH_GPU_UTIL_20261204.md`
> （RTX 4090 48GB，**1.71B / 24L / seq512 / batch1：每步 6,833 次 kernel 发射**，
> 按 Python 调用栈归因，2 步合计 13,666）。
> 标注约定：`[实测]` 来自仓库内已有测量文档/代码注释；`[推算]` 是本设计根据模型配置与代码
> 结构算出来的；`[未验证]` 表示没有证据、不得当结论用。

---

## 0. 基线与现状

### 0.1 基线配置复原（用于把"每步发射数"落到具体调用次数）

`MICROBATCH_GPU_UTIL_20261204.md` 只写了 "1.71B/24L"，cfg 从 `_review/scale_orv.jsonl`
的 `d1024_L24` 行复原（同 harness 产物）：

| 项 | 值 | 来源 |
|---|---|---|
| d / layers / d_ff / E | 1024 / 24 / 4096 / 4 | `scale_orv.jsonl` `d1024_L24` |
| n_q / n_kv_attn | 16 / 16 ⇒ **MHA**（`--csa 1` 时全部层 `global`，`n_kv_attn=n_q`） | `v3_pretrain.py:1553-1555`、`v3_train_cli.py:368-369` |
| vocab / seq / top_k | 96000 / 512 / 2 | 同上 |
| attn_res / attn_res_block | 开 / **4** | `v3_pretrain.py:1131` |
| grad_ckpt | **true** | `scale_orv.jsonl` |
| params | 1,807,495,168（文档写 1.71B） | `scale_orv.jsonl` |

**`grad_ckpt=true` 是解读发射数的关键**：`_checkpoint_layer_multi`
（`v3_train_cli.py:795-831`）前向跑两遍（首遍 `fn(*detach)` 不建图 + 反向时 `fn(*xs)` 重算建图），
所以**前向算子每步发射 = 单遍 × 2**；反向算子每步发射 = 单遍 × 1。
本设计用这个关系反推，与 trace 的 192/192/192 完全吻合（见下），故判定基线确实是 ckpt 开。

### 0.2 工作区在飞实现（**未提交**，非本设计产出）

审查时工作区已有另一个进程/子代理的未提交改动（`git status`：`M cuda.py`、`M __init__.py`），
内容 = **本设计 §1 的反向部分（同形 dim 0）**：

* 内核 `cat0_add_multi`（`cuda.py:1842`）：`e=i/n_per, off=i-n_per*e`，
  `flags[e] ? dst_e[off]=__fadd_rn(dst_e[off], g[e*n_per+off]) : dst_e[off]=g[...]`。
* host 方法 `CudaRuntime.cat0_add_multi`（`cuda.py:6978-7027`）：dst 指针数组 + flags 两次 `h2d`。
* `_cat_cuda.bw` 快路径（`__init__.py:2727-2748`）：条件 `axis==0 && 所有输入同形 && 全 CUDA && 全 requires_grad`。

**设计判断：方向正确，逐位等价论证成立（§1.3），但合入前必须修 5 处**（详见 §1.4）：

| 级别 | 问题 | 位置 |
|---|---|---|
| **P0** | 未排除 **`ts` 里有重复 Tensor**（`T.cat([t,t])`、同一 `GpuBuf` 的两个 Tensor）。重复时 k 个 dst 指向同一块显存 ⇒ 内核内读改写竞态 + 后写覆盖 | `__init__.py:2727-2730` |
| **P1** | `db`/`fb` 出函数即被 GC：`host_hold` 可能在异步 H2D 完成前释放、设备缓冲提前还池。仓库既有做法是 `_zero_keep_alive((...))`（`cuda.py:10908-10919`，用法见 `cuda.py:10888`/`10905`）或 `out.keepalive=(...)` | `cuda.py:7015-7027` |
| **P1** | `total==0` 时 `grid=((0+255)//256,1,1)=(0,1,1)` 非法；`total>2^31-1` 无守卫（seq8192 时 k·n_per 仍安全，但通用 op 必须防） | `cuda.py:7019-7021` |
| **P2** | 两次 `h2d` 可合并为一次（flags 编成 `uint64` 位掩码当内核标量参数，k≤64 时 **零 h2d**） | `cuda.py:7015-7017` |
| **P2** | `_all_same` 未防御 `dst` 与 `g` 别名（当前模型不会发生，但通用 op 应回退） | `__init__.py:2735-2745` |

### 0.3 已证伪的路线：不要做"全局延后 `_acc`"

`_review/_patch_accbatch.py` 留档了那次失败尝试（把 `_acc` 的 `rt.add_` 收进 `_ACC_PEND`，
按形状分组一次 `add_multi_same`）。**数值失败的机理（本次读码确认）**：

* 反向引擎在 `__init__.py:1414-1437` 是"按逆拓扑序**逐节点**调 `node._backward(g, grads)`"，
  传入的 `g = grads.get(id(node))`，**没有节点间同步**；正确性依赖"该节点的所有梯度贡献
  已按流顺序发射完毕"。
* 把 `add_` 延后到 pending 后，`node._backward` 可能在 pending 未 flush 时**读取/转写 `g`**
  （典型：`_acc(grads, self, rt.transpose2d(g))`、`rt.mul_bcast(g, ...)`）⇒ 读到半成品梯度。
* 补丁只在"阈值/backward 收尾"flush（`_patch_accbatch.py:126-135,144-149`），中间没有任何
  "读前 flush"钩子 ⇒ 必然错；同时每次 flush 的 2×`h2d` + 分组也变慢。

**本设计的边界**：所有融合都**限定在单个算子的 `_backward` 内部**，且在该 `_backward`
返回前把内核全部发射到同一条流上；下游读取者在流上排在后面 ⇒ 由流的顺序保证，不碰全局时序。
**不要再提"全局延后累加"。**

---

## 1. 任务 1（首要）：cat 反向多片累加 + 前向融合

### 1.1 现状与调用链（证据）

AttnRes 的拼接（`v3_attnres.py:147-186`，`block_attn_res_cat`）：

```python
Vs = blocks + [partial_block]        # 全部 [B, Tn, D]
V = T.cat(Vs, dim=0)                 # [NB*B, Tn, D]，v3_attnres.py:175
```

`cat` → `_cat_cuda`（`__init__.py:2694-2756`）：

| 阶段 | 代码 | 发射 |
|---|---|---|
| 前向 | `dst = rt.empty(out_shape)`；逐输入 `rt.cat_place(src, dst, axis, off)` | **NB 次** |
| 反向 | 逐输入 `part = rt.cat_extract(g, axis, off, span, shape)`；`_acc(grads, t, part)` | **NB 次 extract** + (已有梯度则 1 次 `add_`) |

内核：`cat_place`（`cuda.py:2100-2111` 源码 / `7030-7057` host；`dst[di]=src[i]` 纯拷贝）、
`cat_extract`（`cuda.py:7058-7090`；`dst[i]=src[si]` 纯拷贝）；
`_acc`（`__init__.py:2253-2264`）：首份直接挂、后续 `rt.add_`（`cuda.py:9890-9913`，
标量核 `fused_add_ip` `cuda.py:3311` 与 float4 核 `fused_add_ip_v4` `cuda.py:3525`
都是逐元素 `__fadd_rn`）。

**切片视图能力（题目要求核查）**：

* `GpuBuf.__slots__`（`cuda.py:4002-4004`）没有 offset 字段；视图共用 `ptr`；
  `reshape` 是零拷贝元数据视图（`cuda.py:7512-7527`）。
* **但偏移视图已经存在**：`CudaRuntime.sub_view(buf, shape, elem_offset=0)`
  （`cuda.py:7759-7788`，注释写明用于 MoE 权重连续存放场景），返回
  `GpuBuf(ptr + off*4, ..., view_of=buf)`，`_token=None`（析构不还池）、`keepalive=buf`。
* ⇒ **方案 A（新增视图构造）不必要**，`sub_view` 就是现成的偏移视图；
  方案 B（内核内按 entry 偏移切片）只需 `g + e*n_per`（同形）或前缀和 offset（变长）。

> **对"用 sub_view 直接把 g 的切片当块梯度"的判决：不可行。**
> g 是 cat 输出来的那一块，NB 个块共享同一块内存；一旦把 `sub_view(g,…)` 当作某个块的
> 梯度缓冲，后续 `_acc` 的 `add_` 会写坏同一块 g（其他块、其他消费者还在读）。
> 视图只能**用于读**；块梯度必须落到**独立 dst**。这正是"一次内核读 g NB 段 + 写 NB dst"的设计。

**每步次数（结构推算，与 trace 对账）**：

| 站点 | 结构推算/步 | trace 实测/步 | 备注 |
|---|---:|---:|---|
| AttnRes `cat_place` | 320（40 次 cat ×2 遍；NB 合计 160/遍） | **334** | 差 14 [未验证] 来源 |
| AttnRes `cat_extract` | 160（40 次 cat ×NB 合计 160） | 160（由 263 − MoE 96 − ~7 反推） | |
| MoE `cat_place` | 192（24L×E4×2 遍） | **192** | 精确吻合 |
| MoE `cat_extract` | 96（24L×E4） | 96 | |
| 合计 cat 相关 | 768 + 若干 `add_` | cat_place 526 + cat_extract 263 ≈ **789/步** | |

（NB 逐层增长：`blocks` 每 4 层收一块，第 i 层 `NB=i//4+1`，前 4 层 `blocks` 为空直接
`return partial_block`（`v3_attnres.py:163-164`），所以只有 20 层、40 次 cat；
`sum NB = 160`/遍。）

### 1.2 设计

**D1（同形 dim0，已在飞）**：`cat0_add_multi(g, dsts, flags)` —— 一个内核完成"切 NB 段 +
首份拷贝/累加"。语义：

```
for e in 0..k-1:                       # 每段等长 n_per
  for q in 0..n_per-1:
     dst[e][q] = flags[e] ? __fadd_rn(dst[e][q], g[e*n_per+q]) : g[e*n_per+q]
```

**D2（变长 dim0，必须补——MoE 的 cat 全是变长，D1 覆盖不到）**：
`cat0_add_multi_var(g, dsts, sizes, flags)`：第 e 段长度 `sizes[e]`，g 中偏移
`src_off[e]=prefix_sum(sizes)[e]`；grid.y = e（k≤65535），grid.x 覆盖 `max(sizes)*inner`，
或每段自取 `ceil(sizes[e]*inner/256)` 个 block（更均衡）。前向对应
`cat0_place_multi(srcs, dst)` / `cat0_place_multi_var(srcs, dst, sizes)`。

**前向融合（尚未有人做，是本设计的主要增量）**：
一个内核 `cat0_place_multi`（同形）把 k 段拷进同一 dst。内核要做的事和 k 次 `cat_place`
逐字节相同（纯拷贝），只是把 k 次发射并成 1 次。

**指针怎么交给内核（三选一，按风险/成本排序）**：

| 方案 | 做法 | 每次调用主机成本 | 适用 |
|---|---|---|---|
| **(a) 设备指针数组**（在飞方案） | 主机打包 uint64 指针数组 → `h2d`（仓库先例 `_ptrs_and_sizes`，`cuda.py:10774-10794`，按 float32 位重解释） | 1~2 次 `empty`+`cuMemcpyHtoDAsync`（≈3~6 µs，**不是 kernel 发射**） | 通用、k 任意 |
| **(b) 固定 16 指针参数 + 位掩码** | 内核签名固定 16 个 `const float* s0..s15` + `k` + `uint32 flagmask`；未用传 0 | **0 h2d**（launch 模板只改标量/指针值） | k≤16（本模型 NB≤6、E=4；3B/48L 的 NB≤13、E≤16 都覆盖） |
| **(c) k≤1 回退旧路径** | 只有 1 段时 `cat_place`/`cat_extract` 本身就是 1 次发射，融了不省 | — | 边界 |

建议：**前向用 (b)**（前向没有"已有梯度"的分支，内核极简，固定 16 参数最划算）；
**反向先用 (a)** 合入在飞实现（有 `h2d` 但收益仍为正：k=6 时省 5 次发射 ≈15 µs vs h2d ≈5 µs），
后续 profile 若显示 h2d 占比高再切 (b)。

**为什么不用 `add_multi_same` 那种"src/dst 指针数组 + 每张量相同 n"的通用形态**：
cat 反向的 NB 个 dst 每个只写一次（同形时按段唯一映射），需要的是"一次内核内 k 个 **不同**
dst"；`add_multi_same` 是"k 对 (dst,src) 同形原地累加"，多一层"取 old"的分支，且当时是接在
`_acc` 全局路径上才炸的。这里复用它的**内核形态**（指针数组 + `total/n_per` 展平），
但**只挂 cat 一个算子**，并在内核里带 `flags` 区分首份/累加。

### 1.3 数值等价性论证（逐元素 add 顺序）

记某块 `t` 在整步内依次收到来自 cat 调用 `c1, c2, …, cm` 的贡献
（同一块被后续所有 res 调用引用；第一步是它被创建后的第一次 cat）。

**旧路径**：`c1` 的 `cat_extract` 产出**纯拷贝** `part1`（无算术），`_acc` 首份直接挂
`grads[t] = part1`；`c_i (i≥2)` 再 `add_`：`grads[t][x] = __fadd_rn(grads[t][x], part_i[x])`。
⇒ 每元素 **m−1 次 fp32 加法**，操作数顺序 = `c1, c2, …, cm`（拓扑序）。

**新路径（D1/D2）**：每次 cat 调用一个内核，每个 (dst_e, q) 由**唯一一个线程**处理：
`flags=0` ⇒ `dst[q] = g[off+q]`（拷贝，位模式与 extract 相同）；`flags=1` ⇒
`dst[q] = __fadd_rn(dst[q], g[off+q])`。
跨调用顺序：所有内核都发射在 `self._stream`（`cuda.py:6306-6320`，`launch` 默认当前流），
主机侧按拓扑序依次发射 ⇒ 与旧路径的加法序列**完全一致**。

**因此（在以下前提全成立时）逐位相同（L1，`max_abs == 0`）**：

1. 同一次调用内**没有两个 entry 写同一个 (dst, q)**。重复 Tensor / 别名 dst 必须主机侧拒绝
   （在飞实现缺这条，P0）。
2. 内核用 `__fadd_rn`（或普通 `+`，NVRTC 默认 round-to-nearest、无 `-ffast-math`/
   `-ffp-contract` 影响：这里没有乘加，不会生成 FMA）——与 `fused_add_ip` 一致。
3. `flags` 的判定与旧路径的"首份/后续"判定同源：都看 `grads.get(id(t)) is None` 的**同一时刻**。
4. 不引入原子、不改变每个 dst 内元素的**加法顺序**（每个元素只有一次 add）。
   注意与 `index_scatter_add`/`scatter_add_rows` 那类 **atomicAdd** 融合不同：那种会有
   运行间低位不确定（`docs/DP_OVERLAP_2026-11-21.md` 已记录 MoE 反向原子顺序非确定）。
5. `-0.0 / NaN / Inf`：拷贝路径无算术（位模式不变）；唯一一次加法与旧路径同一 `__fadd_rn`。

> **与"全局延后"的本质区别**：这里每个 dst 在**该算子自己的** `_backward` 返回前就完成了
> 全部写发射；不存在"下游 `_backward` 读它时还没加完"的窗口（§0.3 的失败原因正是那个窗口）。

### 1.4 实现要点（含对在飞补丁的修改建议）

```python
# __init__.py::_cat_cuda  —— 反向快路径（修改在飞版本）
_fast = (axis == 0 and len(ts) > 1
         and len(set(shapes)) == 1
         and all(t.device == "cuda" for t in ts)
         and all(t.requires_grad for t in ts)
         # P0：重复/别名拒绝
         and len({id(t) for t in ts}) == len(ts)
         and len({int(t._gpu.ptr) for t in ts}) == len(ts))

def bw(g, grads):
    if _fast:
        dsts, flags = [], []
        for t in _ts:
            old = grads.get(id(t))
            if old is None:
                d = rt.empty(tuple(t.shape))          # 首份：独立新缓冲（不复用 g 的视图）
                flags.append(0)
            else:
                d = old; flags.append(1)
            if _overlaps_g(d, g):                     # P2 防御：回退慢路径
                return _slow_bw(g, grads)
            dsts.append(d)
        rt.cat0_add_multi(g, dsts, flags)             # 1 次发射
        for t, d in zip(_ts, dsts):
            grads[id(t)] = d
        return
    _slow_bw(g, grads)
```

内核侧修改建议（相对在飞版）：

* `flags` 改为 **uint32 位掩码标量参数**（k≤32；k>32 用第二个 uint32 或回退 h2d flags）：
  `if ((mask >> e) & 1u) ...` —— 去掉一次 `h2d`。
* 同形核按 **2D grid**：`grid=(ceil(n_per/256), k)`，`e=blockIdx.y`（`n_per=524288` 时
  `blockIdx.x` 每次块内 `e` 恒定，不再做整数除法；且 `dp[e]` 每个 block 只读一次）。
* `total>2^31-1` / `n_per==0` 主机侧回退。
* 调 `self._zero_keep_alive((db, fb))`（或 `g.keepalive = (g.keepalive, db, fb)`）保住
  异步 H2D 的目标/主机缓冲；指针数组按 `uint64.view(float32)` 上传（`h2d` 只吃
  float32/uint16，见 `cuda.py:10715-10719` 的坑注释）。
* 新增 `TG_NO_CATFUSE=1` 总开关（仓库 opt-in 纪律，`docs/FUSION_ACCEPTANCE.md` §规矩）。

**变长版（D2，MoE 用）内核骨架**（设计，不实现）：

```cuda
// meta 每项 16B:{int64 src_off; int32 size; int32 flag}；dst 指针数组另传
extern "C" __global__ void cat0_add_multi_var(
        const float* g, const float* raw_dst, const float* raw_meta,
        int k, int inner) {
    int e = blockIdx.y;
    const long long* dp = (const long long*)raw_dst;
    const long long src_off = ((const long long*)raw_meta)[2*e];
    const int sz = ((const int*)raw_meta)[4*e+2];
    const int flag = ((const int*)raw_meta)[4*e+3];
    float* d = (float*)dp[e];
    const float* s = g + src_off;
    for (int q = blockIdx.x*blockDim.x + threadIdx.x; q < sz*inner; q += gridDim.x*blockDim.x)
        d[q] = flag ? __fadd_rn(d[q], s[q]) : s[q];
}
```

（MoE 的 `inner=d=1024`、`outer=1`、每专家 `size=N_e`；前向同构：一个 dst + 每项
(src_ptr, dst_off, size)。）

### 1.5 验证协议（cat 部分；全部按仓库三层判据）

**A. 分支级 L1（必须先过）**

1. 新单测 `tests/test_cat_multi.py`（新建）：
   - k ∈ {2,4,7,13}、`n_per` ∈ {1, 1024, 524288}、bool 组合"哪些 dst 已有 old"（2^k 抽样）；
   - 旧路径（`cat_extract`+`add_`）vs 新路径，**`max_abs == 0`**（`np.array_equal`）；
   - 边界：重复 Tensor（应回退慢路径且结果与旧路径逐位相同）、零元素、`total>2^31`（应回退）、
     非连续/lazy-T 输入（应走慢路径）；
   - 变长版：size 全同 / 全异 / 含 0 / 极端不均衡（1 vs 4096）。
2. 现有 `tests/test_ckpt_multi.py` 必须通过（AttnRes 的新路径在 ckpt 重算里跑，§1.6 风险点）。
3. `python -c "import ast; ast.parse(open(...,encoding='utf-8').read())"` + 相关 pytest 子集。

**B. 端到端 L1（改前 vs 改后，逐位）**

* `TG_DETERMINISTIC=1`（见 `docs/DETERMINISM.md`）跑 **40 步**，同一数据/同一种子，
  对比每步 `loss`、`gnorm` 的 **repr/字符串逐位相同**，并对比训练后**全参数 sha256**
  （仓库 CHANGELOG 的惯例判据）。
* `TG_LAUNCH_STATS=1`：期望 `cat_place` 526→128、`cat_extract` 263→64（按实测基线），
  总发射 6833→约 6,300（只做 cat 两项时）。
* `TG_LAUNCH_TRACE=1`：确认 `cat_place<-cat<-block_attn_res_cat` 与
  `cat_extract<-bw` 两个站点数量按预期下降。

**C. 性能**

* 3 轮交替 A/B（`TG_NO_CATFUSE=1` vs 默认），取中位步时；极差不得重叠（`FUSION_PLAN` §4.4）。
* 记录 b1/b4/b8 三档（cat 融合与 batch 无关，但相对收益随步时变化）。

**D. 容差**

* 期望 **0（逐位）**。若实测出现非零，**不许放宽容差**，按 §1.3 的 5 条前提逐条查
  （最可能是 P0 重复 dst 或 flags 时刻不对）。

### 1.6 收益 / 风险

**发射收益（按实测基线，cat 两项）**：

| 项 | 当前/步 | 融合后/步 | Δ |
|---|---:|---:|---:|
| AttnRes `cat_place`（含 ckpt 重算 2 遍） | 334 | ~80 | −254 |
| MoE `cat_place`（变长，含 2 遍） | 192 | 48 | −144 |
| AttnRes `cat_extract` | 160 | 40 | −120 |
| MoE `cat_extract` | 96 | 24 | −72 |
| **合计** | **782** | **192** | **≈ −590/步（−8.6%）** |

**墙钟 [推算]**：发射开销 590×3~4 µs ≈ 2.1 ms；反向少一次"写 part + 读 part"的全尺寸往返
（≈160×2 MiB×2 + 96×… ≈ 0.9 GB/步，≈1 ms）；池分配减少（每次 `cat_extract` 一块 2 MiB）。
⇒ **b1 约 −0.7%~−1.5%**（0.42 s 步时下 −3~−6 ms），对 b8 基本无感（<0.3%）。
**显存**：无显著变化（dst 本来就要分配）；少一层临时 part 缓冲，峰值 −几十 MiB [未验证]。

**风险**：

| 风险 | 等级 | 缓解 |
|---|---|---|
| 重复/别名 dst 竞态（P0） | **高**（静默错数） | 主机侧 id+ptr 双去重，不满足即回退 |
| ckpt 下 leaf `.grad` 路径（引擎 `__init__.py:1423-1447`）语义变化 | 中 | 跑 `test_ckpt_multi.py`；分支级单测直接构造 ckpt 场景 |
| 临时缓冲生命周期（P1） | 中 | `_zero_keep_alive` / keepalive |
| `g` 与 dst 别名（P2，通用 op） | 低 | 指针区间重叠检查后回退 |
| 未来 `cat` 用法扩展（新的同形 dim0 cat）自动走快路径 | 中 | 快路径条件保守 + `TG_NO_CATFUSE` + 单测覆盖失败回退 |

---

## 2. 任务 2：MoE dispatch 三连（`index_gather` / `situ_glu` / `cat_place`）

### 2.1 现状与每步次数

调用链（`v3_moe.py:186-226`，`top_k=2` 时经 `moe_topk_orv` 合并路径 `127-168` 进入）：

```python
xs   = index_select(x, 0, order)        # 1 次 gather_rows          moe.py:202
g_sorted = gate[order]                  # 1 次 gather_flat (1-D)    moe.py:204
for e in range(E):                      # E=4
    rows  = xs[start:end]               # ① 1 次 index_gather/专家  moe.py:214
    g, u  = rows @ W1[e].T, rows @ W2[e].T   # 2 次 gemm_nt
    y_e   = situ_glu(g,u) @ W3[e].T     # ② 1 次 situ_glu_fwd + 1 次 gemm_nt
    parts.append(y_e)
y_sorted = cat(parts, dim=0)            # ③ E 次 cat_place          moe.py:221
out = scatter_add(y_sorted * g_sorted.reshape(-1,1), order, n_rows)  # moe.py:226
```

trace 实测/步：`index_gather` 192、`situ_glu` 192、`cat_place` 192 —— 正好
= 24L × E4 × 2 遍，三项都来自 ① ② ③。**合计 576/步（8.4%）。**

### 2.2 三步能否合并成 1 个内核？——**不能**（有明确的数据依赖证明）

依赖链：`slice` → `GEMM(W1)` → `situ_glu` → `GEMM(W3)` → `cat`。
① 的输出是 ② 的输入矩阵，② 的输出是 `situ_glu` 的输入，`situ_glu` 的输出是第三个 GEMM 的
输入，第三个 GEMM 的输出是 ③ 的输入。中间两次是 **cuBLAS 调用**
（`gemm_nt`，`cuda.py:9221-9238`），不是可融合的逐元素算子；一个 CUDA kernel 无法调用
cuBLAS 并在其内部继续做后处理（除非自写 GEMM 并把激活做进 epilogue —— 属"新算子开发"，
且会失去 cublas 的算法选择，不在本设计范围）。
**结论：三项不可能合并为 1；能合并的是"同类项"**：把 E 次同类发射压成 1 次，以及删掉不必
要的那一类（切片）。

### 2.3 替代设计（分档，按风险从低到高）

**M1（低风险，推荐先做）：三类各自"多专家一次发射" + 切片零拷贝**

1. **切片改零拷贝视图（省前向 192/步）**
   `rows = xs[start:end]` 的 forward 改成 `Tensor._from_gpu(rt.sub_view(xs._gpu, (cnt,d), start*d))`，
   不再 `index_gather`（`_getitem_cuda`，`__init__.py:1971-1994`）。
   * backward **保持原样**：`zeros + index_scatter_add`（`__init__.py:1989-1994`），
     因此不改 autograd 语义、不改数值（1 次 memset 不算 kernel 发射；1 次 scatter kernel 保留）。
   * 收益：前向 −E×24×2 = **−192/步**；附带省掉每专家一块 `cnt×d` 的临时拷贝。
   * 实现位置：`_getitem_cuda` 增加"首轴连续切片 + 步长 1 + 底层缓冲连续"的 view 分支
     （注意：`sub_view` 已挂 `keepalive`，`_token=None`，不会被误 free；若目标张量是
     `_lazy_T`/bf16 存储则走旧路）。
2. **`situ_glu_multi`：E 个专家的 (g,u,out) 一次发射（省 216/步）**
   `situ_glu_fwd`（`cuda.py:616-626`）是逐元素算子，β 相同、dtype 相同；把 E 组
   (g_ptr, u_ptr, out_ptr, size) 打包（沿用 `_ptrs_and_sizes` 模式 `cuda.py:10774`）即可
   1 次发射；反向 `situ_glu_bwd`（`cuda.py:631-647`）同理。收益：前向 192→48（−144）、
   反向 96→24（−72）。
3. **`cat_place_multi_var` / `cat0_add_multi_var`（§1.2 D2）**：MoE 的 ③ 与它的反向已算在 §1。

**M1 合计：≈ −192 − 216 = −408/步，另有 §1 已计的 cat 变长部分（−216/步）。**

**M2（低成本附加项，建议同批做）**

4. **两级 gather 合成一次**（top_k>1 merged 路径）：
   现状 `x_rows = x[tok]`（`v3_moe.py:160`）再 `xs = x_rows[order]`（:202）⇒ 前向 2 次
   gather + 反向 2 次 scatter。主机算 `order2 = np.asarray(tok)[order]` 后直接
   `xs = x[order2]` ⇒ 前向 1、反向 1，**−1 前向/遍、−1 反向/层 ⇒ −3/层 = −72/步**。
   数值：前向逐位相同（同行重排）；反向是 atomicAdd 散射，"两级原子"变"一级原子"，
   低位可能不同（**该路径本来就运行间非确定**，见 `docs/DP_OVERLAP_2026-11-21.md`；
   如果要保持"改前基线"，此项单独开关）。
5. **`gate[order]` 的反向去掉主机往返**：`gate` 是 1-D，`_array_index_cuda.bw`
   （`__init__.py:2028-2053`）对 1-D 会走 `D2H（cuStreamSynchronize!） + np.add.at + H2D`；
   把 `gate` 改成 `gate.reshape(-1,1)` 后再索引即可命中设备路径 `scatter_add_rows`
   （`flat_ok` 分支，`:2039-2043`）。**每层 1 次流同步**，24/步；实测收益未知 [未验证]，
   但去掉中途 `cuStreamSynchronize` 对流水线有利。风险：`g_sorted` 形状要在
   `reshape(-1,1)` 后立即 `reshape(-1)` 还原，注意别把 2-D 门控带进 `mul_bcast`。
6. （可选）**`mul_bcast + scatter_add` 融合**：`out[order[i]] += g_sorted[i]*y[i]`
   一个内核（原子加）。省 1 次发射 + 一遍 4 MiB 读写；数值上把"先乘后原子加"变"乘完直接原子加"，
   结果相同、顺序与现有原子路径一样非确定。

**M3（高风险、单独立项）：整段 MoE 变成 1 个自定义 autograd 节点**
把 `moe_dispatch_orv` 的全部前向/反向收进一个 `_backward`：
前向 = 1 gather + E×3 GEMM + 1 `situ_glu_multi` + 1 `cat_place_multi` + 1 scaled-scatter；
反向 = 自写（situ bwd 多专家 1 次 + E×3 GEMM bwd + 1 次"多段拼回 xs 梯度" fused kernel +
gather/scatter 的 bwd）。**障碍**：ORV autograd 是**单输出节点**模型
（`__init__.py:1414-1447`，每个节点 `_backward(g, grads)` 只收一个 `g`），多输出/多输入的
自定义节点需要自己维护"输出 id → 梯度"的收集，且要与 ckpt（`bw._is_checkpoint`）、
DP 重叠归约钩子（`dp_overlap`，见 `_ov.leaf_ready`）兼容 —— 属于新机制，建议排在 M1/M2
验证通过之后，预计再 **−300~−400/步**（主要是 Python 端 E 次算子构建 + 每专家 2 次
slice 反向）。

### 2.4 障碍清单

1. autograd 单输出限制（M1-1 用"保留 slice op、只换 forward 实现"绕开；M3 才需正面解决）。
2. 各专家行数不等 ⇒ 多张量内核必须变长寻址（§1.2 D2）；按 `max(size)` 取 grid 会浪费
   （top_k=2/E=4 时行数约 256±，浪费很小；E 大或分布偏斜时建议按段分 block）。
3. **不能**把 `W1/W2/W3` 从 list 改成 3-D 张量来"合并 GEMM"：`v3_train_cli.py:371-377`
   明确记录 `W3d[e]` 每次拷贝 4 MiB、一层 ~200 MiB 纯浪费。本设计不改这点。
4. 外层 `index_select(x,0,tok)`/`scatter_add` 的原子语义与 cat 不同，不可一起融合。
5. `index_gather` 的 view 化对**所有**用户生效：任何"拿到切片后原地写"的算子都会污染源张量。
   当前引擎没有公开的原地 API（`add_` 只在 `_acc` 内部用），但仍建议 view 分支只对
   `_getitem_cuda` 的"首轴连续、步长 1"情形开，并加 `TG_NO_SLICE_VIEW` 开关。

### 2.5 验证与收益

| 项 | 数值层 | 验证 |
|---|---|---|
| M1-1 切片 view | **L1**（前向逐位；反向未变） | 分支级：slice 输出 vs `index_gather` 输出 `array_equal`；40 步逐位 |
| M1-2 `situ_glu_multi` | **L1**（同一公式，逐元素） | 分支级：单专家 vs 多专家 `max_abs==0`；40 步逐位 |
| M1-3 cat 变长 | L1 | 同 §1.5 |
| M2-4 两级 gather 合成 | L2（反向原子顺序变） | 3 步 loss/gnorm 相同；40 步相对差 <1e-5；单独开关 |
| M2-5 gate 设备反向 | L1 | 梯度 `array_equal`（np.add.at 与 scatter 都是逐元素加，顺序按行） |
| M2-6 scaled scatter | L2（原子顺序） | 同 M2-4 |

**M1 预期发射**：192（slice fwd）+ 288（situ fwd+bwd）= 480 → 0 + 72 ⇒ **≈ −408/步（−6%）**；
加上 §1 的 cat 变长部分，MoE 相关站点合计从 ~960/步 降到 ~250/步。
**墙钟 [推算]**：−408 次发射 ≈1.4 ms + 省 96 次 `cnt×d` 拷贝（≈0.2 GB/步）≈0.2 ms；
`cuMemcpyHtoDAsync` 打包开销与省下的发射大致抵消，净 **−1~2 ms/步（b1 −0.3%~−0.5%）**。
风险：中低；主要风险在 view 语义扩散与 gate 形状改写。

---

## 3. 任务 3：GEMM 前 materialize 转置

### 3.1 现状（证据）

* 注意力 4 个线性层都是 **3-D × 2-D 惰性转置**矩阵乘：
  `x @ wq.transpose(0,1)`、`wk`、`wv`（`v3_ops.py:382-384`）与
  `out @ wo.transpose(0,1)`（`v3_ops.py:432-433`）。
* `__matmul__` → `_matmul_cuda`（`__init__.py:1038-1043,1086`）。因为 `self.ndim==3`，
  2-D 惰性转置的快速分支（`1104-1178`）不命中，落到 `_matmul_cuda_nd`
  （`1179-1181`，定义 `1278-1361`）。
* `_matmul_cuda_nd:1282-1285` 调用 `_materialize_lazy_T`（`1198-1215`）⇒
  `rt.transpose2d(src._gpu)`（`cuda.py:6499-6517`）**每层 4 个 4 MiB 权重的真实转置拷贝**，
  且转置结果作为 `_parents` 节点被保留到反向（`_acc` 到源权重的路径再转置一次）。
* 配置（§0.1）：MHA ⇒ `wq/wk/wv/wo` 全是 `[1024,1024]`（4 MiB）。
  trace：`transpose2d` **192/步** = 24L × 4 × 2 遍，精确吻合；`permute` 192/步
  = 注意力 4 次 `transpose(1,2)` × 24L × 2 遍（**不是** GEMM 物化，别混在一起）。
  反向还有权重梯度的转置（每层 1 次，≈96/步）[推算，未在 top 站点单列]。

**代价 [推算]**：转置是纯拷贝（`transpose2d` 朴素核：`b[c*rows+r]=a[i]`，
`cuda.py:424-432`，写完全不合并）。

* 流量：192 × 8 MiB = **1.5 GiB/步**（读+写）；朴素核实测约 **168 GB/s**
  （`cuda.py:6506-6510` 注释：2048×1024 上 168.3 GB/s，分块版 704.5）⇒
  **≈9 ms/步**，占 b1 步时 418 ms 的 **~2.2%** [推算；必须实测确认]。
* 发射：192/步（+反向 96）。
* 显存：ckpt 下每段只用一小会儿，峰值增量仅几十 MiB；**grad_ckpt 关时**会同时保留
  ~192×4 MiB ≈ 768 MiB（1.71B）/ ≈2.4 GiB（3.32B）[推算]。

### 3.2 3a：按尺寸启用已验证的分块转置（**零风险，先做**）

`transpose2d_tiled` 内核**已经存在**（`cuda.py:401-423`，共享内存 32×33 分块、
写合并），注释里写明"**逐位一致**、大形状快 4.19×"，但 host 侧从未启用，只有一条
TODO：`cuda.py:6506-6511`"按尺寸选择阈值后再启用"。

**设计**：`transpose2d` 内按 `rows*cols` 选择内核：

```python
_TILED_MIN = 256 * 1024          # 待标定；1024×1024=1,048,576 命中，
                                 # 16×512=8,192 / 4×1024=4,096 不命中
if n >= _TILED_MIN:
    tx = (cols + 31)//32
    grid = (tx * ((rows+31)//32), 1, 1); block = (256,1,1)
    self.launch("transpose2d_tiled", grid, block, [ptr,ptr,rows,cols,tx])
else:
    ... 现有朴素核 ...
```

* 数值：**纯置换拷贝，逐位不变**（L1）。
* 收益：把 192 次 1024² 转置从 ~168 GB/s 提到 ~700 GB/s ⇒ **≈9 ms → ≈2.2 ms，省 ~7 ms/步
  （b1 −1.7%）** [推算]；发射数不变（仍 1 次/转置）。
* 风险：只有阈值选错的风险（两端都可 A/B：`TG_TRANSPOSE_TILED_MIN` 环境变量可调）。
* **这是当前性价比最高的一条**，且不改变任何数值基线。

### 3.3 3b：`CUBLAS_OP_T` 免拷贝（推荐，但 **L2**）

**设计**：在 `_matmul_cuda` 里新增"ND × 2D 惰性转置"快速路径（不物化、不求值）：

```python
src = other._lazy_T                       # 原始权重 w，形状 [N,K]
if src is not None and src.ndim == 2 and self.ndim >= 2:
    M = prod(self.shape[:-1]); K = self.shape[-1]; N = src.shape[0]
    if K == src.shape[1]:
        X = rt.reshape(self._gpu, (M, K))          # 零拷贝视图
        C = rt.gemm_nt(X, src._gpu)                # C[M,N] = X @ w^T，一次 cuBLAS
        out = Tensor._from_gpu(rt.reshape(C, self.shape[:-1] + (N,)), ...)
        # 反向：
        #   dX[M,K] = G[M,N] @ w[N,K]          -> rt.sgemm(G, w)
        #   dW[N,K] = G^T @ X                  -> rt.gemm_tn(G, X)
        #   直接 _acc 到 self 与 src；**不把惰性节点 other 放进 _parents**
```

要点：

* 前向直接用 `w` 原缓冲 + `CUBLAS_OP_T`（`gemm_nt`，`cuda.py:9221`）⇒ **零拷贝**。
  这正是 PyTorch `nn.Linear` 的做法（权重 `[out,in]`，`addmm` 用 op=T），比"物化再乘"
  更接近参考实现。
* 反向：`dA = sgemm(G,w)`；`dW = gemm_tn(G,X)` **直接得到 `[N,K]`**，与旧路径
  `transpose2d(gemm_tn(X,G))` 相比：求和的乘数集合相同、m 顺序相同，且转置是精确置换、
  乘法交换在 IEEE 下逐位相同 ⇒ **数学上同一结果**；但 cuBLAS 调用形状/op 标志不同，
  **低位不保证逐位** ⇒ 按 **L2** 报（`FUSION_ACCEPTANCE.md` 已把"批量转置 GEMM"定为 L2）。
* `_parents` 用 `(self, src)` 绕过惰性节点：该节点仍可被其他消费者使用，其自身 `_backward`
  照旧；只是本算子不再经它，避免一次多余转置。
* 需要覆盖的 case 必须**显式回退**旧路径：
  - `self._gpu` 不是按 `self.shape` 打包的连续块（`int(buf.n) != M*K`）；
  - `self` 有 `_lazy_T`/`_bf16_store`（`_gpu` 会触发物化/升精度，语义不同）；
  - `fp16_gemm` 开启（2-D 路径有专门的 fp16 分支 `__init__.py:1110-1128`；ND 路径建议
    先只做 fp32，fp16 开时回退，避免两套精度口径）；
  - K 很小（`_numpy_exact_gemm` 的精确性分支 `cuda.py:9181` 是给 Muon 的，ND 路径不涉及）。

**收益**：−192（前向）+ −96（反向权重转置）发射/步；流量 −1.5 GiB/步（前向 1.5 GiB−<GEMM 本身>）；
`b1` 步时 **−2~4 ms**（转置核消失）；B>1 时把 batch 折进 M 变成单次大 GEMM，
还能再省（原有 N,N strided-batched 分 batch 调用）。

**风险**：

| 风险 | 说明 / 缓解 |
|---|---|
| 数值换 GEMM 内核（L2） | 3 步 loss/gnorm 相同 + `lab/prof/bmm_branch_check.py` 给分支差量级 + L3 parity ≤1e-5；**必须**新增 `TG_NO_ND_GEMM_FAST=1` 回退开关；不得宣称逐位 |
| step-0 baseline 变化 | 仓库多年用"step0 loss 精确值"当回归判据（如 11.713755）；此改动会改它 ⇒ 需 lead 批准并登记**新基线**，以后回归与两条基线分别对 |
| 反向 `_parents` 绕过惰性节点 | 若某处依赖 `other.grad`/`other` 参加 topo（如 `out._backward` 被外部替换）会静默错；先写专项单测：`x @ w.T` 的 `w.grad` 与旧路径 `allclose` 且形状 `[N,K]` |
| 权重被多处复用 | `out @ wo.T` 里 `wo.T` 只在 matmul 用；若同层权重还被其它算子用，`src` 的多份梯度由 `_acc` 正常累加 |
| AMP/fp16 交互 | 见上，先 fp32-only |

### 3.4 验证协议（3a/3b）

1. **3a（L1）**：`transpose2d` 新旧内核输出 `array_equal`（覆盖 1024²、2048×1024、16×512、
   4×1024、非 32 倍数形状如 1000×1000/37×411）；40 步 loss/gnorm **逐位相同**；
   `TG_LAUNCH_STATS` 发射数**不变**；3 轮 A/B 中位步时。
2. **3b（L2）**：
   - 分支：`x @ w.T`（x=3D）的 forward `max_abs` vs 旧路径（期望 ≤1e-6 相对，记录实测）；
     `x.grad`、`w.grad` 相对差量级（期望 ≤1e-6）；形状必须精确相等；
   - `bmm_branch_check.py` 式分支检查：3 步 loss/gnorm 完全相同（L2 判据）；
   - 40 步 loss/gnorm 曲线：与**新基线**逐位相同（同配置两次运行），与**旧基线**相对差
     记录（期望 <1e-4，混沌放大另计，参考 `AUDIT_ORV_3B_20261203.md` 的 5.8e-3 口径）；
   - L3：`bench/parity/faithful_parity.py` logits ≤1e-5；
   - 发射：`transpose2d` 192→0、反向 96→0；总发射 6833→约 6,545（只做 3b 时）；
   - 性能：3 轮 A/B 中位；显存（`pool_stats`）同口径对比。
3. **顺序建议**：先合 3a（不改数值），2 周内再排 3b（需新基线审批）。

---

## 4. 排序总表与每项验证协议

**收益口径**：发射 = 每步 kernel 次数（基线 6,833）；墙钟 = b1（418 ms）[推算]；
数值层按 `docs/FUSION_ACCEPTANCE.md` 的 L1/L2/L3。

| # | 项 | Δ发射/步 | Δ墙钟 @b1 [推算] | 数值层 | 风险 | 前置/依赖 | 验收要点 |
|---|---|---:|---:|---|---|---|---|
| **1** | cat 反向多片累加（§1，同形已在飞 + 变长补全 + P0/P1 修复） | **−192** | −1~2 ms | **L1** | 中 | 修 §0.2 的 P0/P1；`test_ckpt_multi.py` | 分支 `max_abs==0`；40 步逐位；cat_extract 263→64 |
| **2** | cat 前向多方拷贝融合 `cat0_place_multi`（§1.2） | **−398** | −1.5~3 ms | **L1** | 中 | 与 1 复用指针数组机制 | 分支 `array_equal`；cat_place 526→128 |
| **3** | MoE 切片零拷贝视图（§2.3 M1-1） | **−192** | −0.8~1.5 ms | **L1**（反向未变） | 中 | view 语义扩散防护 + 开关 | slice 输出逐位；40 步逐位 |
| **4** | MoE `situ_glu_multi`（§2.3 M1-2） | **−216** | −0.8~1.5 ms | **L1** | 中 | 变长多张量内核 | 单/多专家 `max_abs==0` |
| **5** | 3a 转置按尺寸用分块核（§3.2） | 0（时间项） | **−5~8 ms** | **L1** | **低** | 无（内核已在） | 新旧核 `array_equal`；步时 A/B |
| **6** | 3b ND×2D 免物化 GEMM（§3.3） | **−288** | −2~4 ms | **L2** | 中高 | 新基线审批；回退开关 | 3 步 loss/gnorm 相同；L3 ≤1e-5 |
| 7 | MoE 两级 gather 合成（§2.3 M2-4） | −72 | −0.3 ms | L2 | 低中 | 单独开关（原子顺序变） | 3 步同、40 步 <1e-5 |
| 8 | `gate[order]` 设备反向（§2.3 M2-5） | 0 | 未知（去 24 次流同步） | L1 | 低中 | 形状改写 | 梯度 `array_equal` |
| 9 | MoE scaled-scatter 融合（§2.3 M2-6） | −24 | −0.2 ms | L2（原子） | 中 | 单独开关 | 同 7 |
| 10 | MoE 单节点（§2.3 M3） | −300~400 | — | L1/L2 | **高** | 1~4 完成后再评估 | 独立设计文档 |

* **只要 1~5**：Δ发射 ≈ **−1,000/步（−15%）**，b1 墙钟 **−8~15 ms（−2%~−3.5%）** [推算]。
* **加上 6**：Δ发射 ≈ **−1,288/步（−19%）**，b1 **−3%~−5%**；b8 相对收益约 **1/3.4**
  （步时 1.43 s）⇒ **−1%~−1.5%**。
* 发射开销的"地板"：1,000 次 × 3~4 µs = 3~4 ms（不含 GPU 执行与 Python 包装开销），
  所以**保底 −1% 左右**；上限受 `FUSION_ACCEPTANCE.md` 的先例影响（该文档记录
  "4 层 −245 发射 ⇒ 24 层 −1,200+ 发射 ⇒ 墙钟 −9.9%"；若真是线性，本方案上限可到 −5%~−8%，
  但**没有实测，不作承诺**）。

**每项统一的验收纪律**（来自 `docs/FUSION_PLAN_2026-11-23.md` §4 / `FUSION_ACCEPTANCE.md`）：

1. `ast.parse` + 相关 pytest 子集（含 `test_ckpt_multi.py`）通过；
2. 分支级 micro parity（L1 项 `max_abs==0`；L2 项记录差量级）；
3. 端到端：`TG_DETERMINISTIC=1` 40 步（本设计统一用 40 步，因为基线本身是 40 步口径）
   loss/gnorm 逐位（L1）或"3 步完全相同 + 曲线相对差记录"（L2）；参数 sha256（L1 项）；
4. 性能：3 轮交替 A/B 中位，极差不得重叠；记录 b1/b8；
5. 每个新开关默认**关**，文档写支持矩阵/回退；
6. 负结果同样入档（仓库已有 `MoE_DEV +1.7%` 的负结果先例）。

---

## 5. 未验证 / 待确认（不要当结论）

1. **trace 归因是粗粒度**：`launch()` 的归因只保留调用栈最后 4 帧
   （`cuda.py:6306-6320`，`_key = "<-".join(f.name for f in reversed(_fr[-4:]))`），
   文档把站点合并展示。`transpose2d/permute` 的精确拆分、反向权重转置是否在 192/步 内，
   需要重新跑一次带原始 dump 的 trace 确认（本设计只能从"24L×4×2"反推吻合来判定）。
2. `AttnRes cat_place` 实测 334/步 vs 结构推算 320/步，**差 14 未解释**（可能还有别处
   同函数名的 cat，或层数/块数与我复原的 cfg 有出入）。
3. 墙钟收益全部是**推算**（基于 3~4 µs/发射 + 朴素转置核 168 GB/s + 2 MiB 块 ~1 TB/s 估算），
   没有跑 GPU。尤其"转置 ≈9 ms/步"必须实测（它决定 3a 是否真值得做）。
4. 1.71B 的 batch/grad_ckpt 等开关来自 `_review/scale_orv.jsonl` 的同 harness 产物；
   若 `MICROBATCH` 那次实测用了不同开关，本设计的次数换算要重算（方法已给，结论不依赖具体数）。
5. `sub_view` 视图用作 `Tensor._gpu` 的通用安全性（其他算子是否假设"缓冲独占/可原地写"）
   需要在 M1-1 前做一次全量 grep（本设计只确认了 `_acc`/`add_` 不写输入）。
6. 3b 的数值差量级（L2）与 step-0 新基线值需要 lead 批准后才可落地。
7. 本设计未覆盖但值得排期的同类项：
   - `mul_bcast<-bw` **554/步**（AttnRes 残差反向的广播乘，文档里是最大单项之一）；
   - `add_<-_acc<-bw` **674/步**：**不做全局延后**（§0.3）；可做的安全子集是"把
     producer 内核的 epilogue 直接写 `+=`"（一次一个算子，与 cat 同思路）；
   - 反向权重梯度的 `transpose2d`（若 trace 证实存在，3b 可顺带消掉）。

---

## 附录 A. 行号快照（2026-12-04 16:20，commit 46c4b24 + 未提交 cat 补丁）

| 锚点 | 位置 |
|---|---|
| `_cat_cuda` / `cat` | `python/tgai_go/train/__init__.py:2694-2756` / `2759` |
| 在飞反向快路径 | `__init__.py:2727-2748` |
| `_acc` | `__init__.py:2253-2264` |
| `_from_gpu` | `__init__.py:764-788` |
| 反向引擎（单输出节点/leaf .grad/pop） | `__init__.py:1379-1451` |
| `_getitem_cuda` / `_array_index_cuda` | `__init__.py:1971-1994` / `1996-2053` |
| `_matmul_cuda` / `_materialize_lazy_T` / `_matmul_cuda_nd` | `__init__.py:1086-1196` / `1198-1215` / `1278-1361` |
| `block_attn_res_cat` | `python/tgai_go/train/v3_attnres.py:147-186` |
| `moe_dispatch_orv` / `moe_topk_orv` | `python/tgai_go/train/v3_moe.py:186-226` / `127-168` |
| `situ_glu_orv` / `situ_gate_orv` / `attention_orv` | `python/tgai_go/train/v3_ops.py:496-516` / `461-493` / `363-433` |
| `_checkpoint_layer_multi` | `python/tgai_go/train/v3_train_cli.py:795-831` |
| `_expand_cfg`（grad_ckpt/attn_res/csa 开关） | `python/tgai_go/train/v3_pretrain.py:1525-1556` |
| `_mlp_half` / AttnRes 层循环 | `python/tgai_go/train/v3_pretrain.py:1077-1121` / `1124-1157` |
| `cat0_add_multi` 内核 / host | `cuda.py:1842-1856` / `6978-7027` |
| `cat_place` / `cat_extract` | `cuda.py:7030-7057` / `7058-7090` |
| `transpose2d`（host） / 朴素核 / 分块核 | `cuda.py:6499-6517` / `424-432` / `401-423` |
| `fused_add_ip` / `_v4` | `cuda.py:3311-3316` / `3525-3533` |
| `add_` | `cuda.py:9890-9913` |
| `sub_view` | `cuda.py:7759-7788`（`view_of` 语义见 `GpuBuf.__init__` `4002-4018`） |
| `_ptrs_and_sizes` | `cuda.py:10774-10794` |
| `_zero_keep_alive` | `cuda.py:10908-10919` |
| `h2d`（异步、float32/uint16 限制） | `cuda.py:6162-6189`（坑注释在 `10715-10719`） |
| `launch`（含 4 帧归因） | `cuda.py:6306-6420`（归因在 `6306-6320`） |
| `sgemm` / `gemm_nt` / `gemm_tn` | `cuda.py:9201` / `9221` / `9240` |

## 附录 B. 参考

* `_tgai_orv/docs/measurements/MICROBATCH_GPU_UTIL_20261204.md`（6,833 发射/步与归因表）
* `_tgai_orv/docs/FUSION_ACCEPTANCE.md`（L1/L2/L3 三层判据与先例）
* `_tgai_orv/docs/FUSION_PLAN_2026-11-23.md`（验收纪律 §4；F3 全局累加已被证伪）
* `_review/_patch_accbatch.py`（失败尝试留档，**不要复用其全局方案**）
* `_review/_patch_catfwdbwd.py` + 工作区未提交 diff（本设计 §0.2 的审查对象）
* `_review/scale_orv.jsonl` `d1024_L24`（1.71B 配置复原来源）
* `python/tgai_go/train/cuda.py` `_LAUNCH_TRACE` 机制（`6306-6320`）
