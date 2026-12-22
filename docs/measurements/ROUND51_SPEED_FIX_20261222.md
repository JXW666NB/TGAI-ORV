# Round 51：V3-1.5B 满配置速度修复（zero-copy detach + fast CE ignore）

用户问：「满配置慢 5.6–10.6× PyT？这绝对不行。」
本轮按用户授权暂停 V100 推理（停止后 GPU 0 MiB 占用），在 V100 上做定位、修复、复测；
**未改模型/数据/优化器配方，未改训练语义**（数值核对见下）。

## 0. 结论（先看）

| 口径（B4×48=192 seq、seq1024、真实 packed_1024/train、amp off、grad_ckpt、ce_chunk512、Muon） | 改前 | 改后 | 说明 |
|---|---:|---:|---|
| 满配置 fast CE step0（`TG_CE_FAST=1`） | **313.78 s** | **94.73 s**（另一次 95.09 s） | **3.31× 提速**；tok/s 626.6→2075.4（2K 口径） |
| 满配置 qk 遥测关闭（`--qk-clip-tau 0`，稳态参考） | — | **90.05 s** | tok/s 2183.2；说明 qk 遥测影响在 run 间噪声量级 |
| ORV fast vs PyT 生产日志（**非同一精度**：ORV amp off；PyT autocast fp16） | 5.6× | **约 1.6–1.7×** | PyT 生产日志 56.22 s/步（3131–3470 tok/s）；**仍未追平**，但已从“10 倍级”降到“1.6 倍级” |
| ORV fast vs ORV exact CE（`TG_CE_FAST=0`，严格对拍路径） | exact 594.49 s | fast 94.73 s | 6.27×；exact 路径语义保留，仅作为严格对拍默认（不用于性能验收） |
| B4×accum1 fast qkoff（单微步，含 opt 2.26 s） | 9.95 s | **4.26 s** | fwd 3.47→0.56 s；bwd 4.04→1.34 s |

**数值/语义核对（未因提速改变）**

- 改前后 full fast step0：loss `11.70034726 → 11.70035277`（+5.5e-6，rel 4.7e-7；来自 fast CE 现在也处理含 ignore 的 chunk）；gnorm `1.01943069`（一致；末位 1.019430689）；qkmax `41.331169`（一致）；qk_clipped 0；n_valid 4085；peak 32625 MiB 一致；fwd 24.53 / bwd 67.82 / opt 2.27 s。
- 与 ORV exact step0（`11.70033038` / gnorm `1.01943075`）相比：loss rel **1.9e-6**，gnorm rel ~6e-8，qkmax 相同。
- zero-copy detach 前：full fast loss/gnorm/qkmax 与改后**逐位一致**（11.70034726 / 1.01943069 / 41.331169）；说明 detach 只改内存管理、没改数值。
- 新 fast CE ignore 小测：24 组 (n,v,ignore 数,mean/sum) 对 exact：loss 相对差最大 **1.93e-7**，grad 相对差最大 **1.12e-7**。

**仍未达成的**

- 未做同精度满配置对照（ORV amp off vs PyT amp16；ORV `--amp gemm` 只快约 3%，且多 ~0.95 GiB，满配置 32 GB 放不下，未采用）。
- 1.6–1.7× 仍不是“追平 PyT”。剩余主要成本：层 checkpoint 重算+反向（~1.2 s/微步）、Python/kernel 发射（118k 次/2 微步）、Muon NS（2.27 s/步）等；无 torch.compile / CUDA Graph / 融合内核。
- 只做了 full **step0** 3 次成功（94.7 / 90.1 / 95.1 s；无重启）；满配置多步稳定性仍按 R45 结论“未验证”（R45 曾主机重启）。

---

## 1. 根因 1：`Tensor.detach()` 在 CUDA 上做了一次 D2H + H2D 拷贝

**定位**：cProfile（B4 accum2 fast qkoff）显示 `_checkpoint_layer_multi` 共 4.3 s；其中 304 次 `x.detach()` 占 **3.31 s**。
`Tensor.detach()` 旧实现：

```python
if self.device == "cuda":
    return Tensor(self.to_numpy().copy())    # ① D2H；② Tensor(...) 在默认 cuda 时再 H2D
```

`_checkpoint_layer_multi`（AttnRes 新路径，v3_pretrain.py:1483/1494）每个 attn/mlp 半段都要
`fn(*[x.detach() for x in xs])`，而 `xs = (x,) + tuple(_blocks)`；block=2 的 16 层里，
每个 micro 要 detach 144 次，且都是 `(B,T,d)` 大张量。**每次 detach = 全张量 D2H + H2D**。

**修复**（`python/tgai_go/train/__init__.py`）：

```python
def detach(self):
    if self.device == "cuda":
        return Tensor._from_gpu(self._gpu, requires_grad=False)  # 共享 GpuBuf，零拷贝
    return Tensor(self.data.copy())
```

GpuBuf 由 Python 引用计数管理；detach 结果无 parents/backward，与原 tensor 共享存储符合 PyTorch detach 语义。
备份见 §5。

**实测效果（B4 accum1，fast CE qkoff）**

| | fwd | bwd | opt | total | loss | gnorm |
|---|---:|---:|---:|---:|---:|---:|
| before | 2.9914 | 3.6006 | 2.2641 | 8.9617 | 11.69068050 | 4.67916658 |
| after | **1.2040** | 3.5683 | 2.2668 | **7.1461** | 11.69068050 | 4.67916658 |

- fwd 2.5× 快（detach 在 fwd 的 checkpoint 处发生）；bwd 不变（recompute 用的是原始 xs，不 detach）。
- 满配置 fast step0：**313.78 → 188.30 s**，loss/gnorm/qkmax/peak 逐位相同；phase fwd=47.10 bwd=138.81 opt=2.26。

## 2. 根因 2：fast CE 只对「本 chunk 没有 ignore」生效，真实打包数据含 ignore → 很多 chunk 走回 numpy 慢路径

**定位**：`_cross_entropy_cuda_numpy` 的 fast 分支原条件：

```python
if (nvalid == n and nvalid > 0 and TG_CE_FAST ...):
```

真实 packed batch 的 `n_valid=4085 / 4092`（每篇文档首 token + padding 为 -100），`_chunked_ce` 把 4092 行按 512 分 8 块；**凡含 -100 的 chunk，nvalid<n → 整块退回 numpy fp32 exact 路径**（`_chunked_ce` 每块走 `_checkpoint_layer`，反向再重算一次）。cProfile 里 `_cross_entropy_cuda_numpy` 1.87 s /2 微步，且 `_checkpoint_layer` 的 CE 反向 2.56 s 级。

**修复**（`__init__.py::_cross_entropy_cuda_numpy`，仅在 `TG_CE_FAST=1` 下生效）：

- 允许 `nvalid>0`（含 `<n`）；
- `ce_fwd_terms` 时把 ignore 行的 target 临时置 0（避免越界读 vocab），取回 terms 后 `tm[~valid]=0`，仍按原 32 线程顺序归约；`reduction='mean'` 除以 nvalid；
- 反向 `ce_bwd` 得到 `(softmax-onehot)/n`；对 `nvalid<n`：用已有 in-place `rt.qk_scale_rows` 全行乘 `scale*n/nvalid`（mean）或 `scale*n`（sum），再逐 ignore 行乘 0；**不分配额外 `[n,v]` 缓冲**（32GB 满配置不能多 196MB）。
- `_chunked_ce` 逐块用 `reduction='sum'`，最后除 nvalid；加权语义不变。

**验证**：24 组小测（n=32/64/130，V=64/300/1000，ignore=0/1/3/10，mean/sum）fast vs exact：loss rel ≤1.93e-7、grad rel ≤1.12e-7。
B4 accum1：loss 11.69068050→11.69068813（+6.5e-7 rel），gnorm 逐位不变；fwd 1.204→0.557，bwd 3.568→1.338，total 7.146→4.264 s（含 opt 2.26）。
满配置 fast step0：188.30→**94.73 s**（fwd 47.10→24.53，bwd 138.81→67.82；opt 2.265 不变）。

## 3. 附带修复：QK 遥测只在最后一个 micro 计算

- 语义：`_qk_max` 一直被每个 micro 覆盖，最终只保留最后一个 micro 的值；
  `apply_qk_clip` 只用 `_qk_max`；`_qk_entries` 不需要每 micro 数据。
- 改动：`return_qk_max=(_qk_collect and _mi == _accum - 1)`。
- 结果：full step0 qkmax 仍 41.331169、qk_clipped 0、loss/gnorm 逐位不变；**但单步墙钟 95.09 s，未看到超过 run 间噪声的收益**
  （两次 fast qk-on：94.73 / 95.09 s；`--qk-clip-tau 0` qkoff：90.05 s）。可能之前 qk 开销已被 detach 修复顺带削掉。
  保留此改动仅因为它去掉 47/48 的重复 O(S²) 扫描，语义确定等价；**不据此宣称“又快了 5 s”**。
- 生产 recipe 仍保留 `--qk-telemetry-every 4`（QK-Clip 语义不变）。

## 4. 仍未解决 / 下一步（供决策）

- **同精度对照未做**：PyT 生产 log 是 amp16；ORV 是 amp off。B4 amp gemm 仅 7.146→6.936 s（约 3%），多约 0.95 GiB，满配置 32,625+~950>32,768 MiB 极可能 OOM；amp both 约 6.91 s 但多 1.4 GiB，同样放不下。**未采用**。
- **剩余成本**（B4 accum2 cProfile，fast qkoff）：
  - 层 checkpoint `bw` 2.42 s /2 微步（重算 + 反向）；
  - Python launch 1.81 s /2 微步（118k 次）；
  - Muon 的 Newton–Schulz 3.0 s /优化器步（opt phase 实测 2.27 s）；
  - 同步/池/读标量等约 0.5–1 s /2 微步。
- **要真正追平 PyT amp16**：需 CUDA Graph/融合内核、真 AMP（省激活+fp16 算力）、或把层内多算子合并；不是本轮一行级修复能完成。当前 1.6× 是 amp off，**若把 ORV 换成同精度 fp32 对照，PyT 会更慢；但我们没有同精度满配置的 PyT 数据，不能宣称“同精度已打平/更快”**。
- 硬件：full step0 本轮成功 3 次（94.73 / 90.05 / 95.09 s），未重启；R45 的 2-step 主机重启原因仍未明，**未重试满配置 2-step**。
- **推理服务**：按用户授权暂停后做本轮测试；测试结束需恢复（见收尾记录）。

## 5. 改动/备份/测试

- 文件：
  - `python/tgai_go/train/__init__.py`：`Tensor.detach` 零拷贝；`_cross_entropy_cuda_numpy` fast CE 支持 ignore chunk。
  - `python/tgai_go/train/v3_pretrain.py`：`return_qk_max` 仅最后 micro（注释同步）。
  - `tests/test_r51_speed_fixes.py`：CUDA-only 两测（zero-copy detach；fast CE ignore vs exact）。
- V100 备份（`D:\orv_work\orv_1036\python\tgai_go\train\`）：
  - `__init__.py.bak_r51_detach`（改 detach 前原版）
  - `__init__.py.bak_r51_cefast_ignore`（改 CE ignore 前，已含 detach 修复）
  - `v3_pretrain.py.bak_r51_qk_lastmicro`（改 qk 前）
- 回归：
  - 本机全量（忽略 `_vk_test.py` 既有采集问题）：**1303 passed, 74 skipped, 23 failed**（失败与 R50 同一批既有环境失败；新增 2 个 CUDA test 本机 skip）。
  - V100：新测 + `test_v3_grad_ckpt_aux` / `test_v3_attnres` / `test_v3_pretrain` / `test_rmsnorm_zero_row` / `test_v3_attention_orv` / `test_grad_ckpt_layers` / `test_ckpt` = **50 passed, 1 failed**（`test_schedule_cfg_and_resume_check` 既有 55 vs 60 已知无关失败）。
- 原始日志/结果：
  - `D:\orv_work\speed_r51\`（B4/B1/B2、amp 各档、post_detach_full_fast、post_detach_cefast_full_fast、postce_full_fast_qkoff、postce_full_fast_qklast）
  - `D:\orv_work\speed_r51_probe_out.txt`、`speed_r51_probe2_out.txt`、`speed_r51_probe4_out.txt`、`speed_r51_probe5_out.txt`
  - `D:\orv_work\speed_r51_v100_tests.txt`

## 6. 口径声明

本轮所有“改后”数字来自 V100-PCIE-32GB（TCC）、`D:\orv_work\orv_1036`、真实 `packed_1024\train`、
`save_v3_1_5b`、seq1024、B4×48、Muon、amp off、grad_ckpt、ce_chunk512、TG_CE_FAST=1（除注明）。
PyT 生产 56.22 s/步来自 `D:\TGAI-V3-1.5B\04_runs\_v3_main_20261018\_train.log` 的 2026-10-18 记录
（不同 seed/init；amp fp16；未在本轮复跑）。因此“1.6–1.7×”是**跨精度、跨日期**的现状对比，不是严格同条件 benchmark。
