# R182 — V100 profile（cProfile）+ PyT 计时口径 + 5090 gdump 离线归因（第一遍，发现映射坑）

> 接 R181（ORV amp gemm 70.96s vs PyT amp16 57.21s，差 1.24×）。本轮三件事，全部 V100/本地实测。

## 1. PyT `fwd_ms` 口径（读 train_v3.py 源码）

- `micro_step()`：`_ev0.record()` → (amp fp16 下 `with autocast: forward` → `aux` → `total.backward()`) → `_ev1.record()`。
  所以 **`fwd_ms` = 最后一个 micro 的“前向+反向”CUDA event 时间**（不是完整前向）；`opt_ms` = optim_step 的 event 时间。
- 换算：PyT `fwd_ms≈1.13s` / micro；步时 60.6/55.7/55.4s = 48 micro × ~1.13s + opt 1.2s + gap…
- ORV amp gemm：`[phase] fwd 15.95 + bwd 52.37` = 68.32s / 48 = **1.423s / micro** → ORV 是 PyT 的 **1.26×**（与总步时比 1.24× 一致）。
  → **差距是均匀分布在 fwd+bwd 的，不是某一阶段特有**；要追 13.5s 得从每 micro 内部找。

## 2. cProfile（V100，amp gemm，B4×accum2，1 步，`_r183_prof.out`）

- 总 36.6s：**build 23.05s**（参数初始化 `v3_train_cli.py:331(p)` 881 次 18.1s；内核编译 3.04s）——是一次性成本，不看。
- 步内（2 microsteps，step_s 7.61s with profiler）可见热点：
  - `cuda.py:7251 launch` 128,238 次 → 1.985s cum（1.27s tottime）→ Python 发射开销 ~26%；
  - `_empty_pool_fast` 147,722 次 → 2.20s cum；`_free_pool_fast` 0.47s；
  - `optim_muon.step` 3.23s（`_newton_schulz5_gpu_fp16` 3.13s，908 张量）→ 与 R51 的 NS 3.0s 一致；
  - `Tensor.backward` 2.84s（2 微步）；`h2d` 5528 次 2.97s（含 build 期上传）；
  - `v3_train_cli.py:882 bw` 64 次 2.66s（grad-ckpt 的 bw）。
- → **最大可动项 = per-op Python dispatch（launch + pool alloc）**；其它是 kernel/算子本身。

## 3. 5090 gdump 离线归因（`_r52_5090/results_5090/gdump_*_s2_step{0,1}.json`）

- 发现：`orv_param_names.json` 的 index 顺序 **与 gdump rows 的 index 不对应**（numel 对不上）→ 按名字列表直接配对会产生大量假差异。
- 改用「step0 值 nearest 匹配」到 PyT 名字（1084/1084 匹配）：类别 gnorm 比（ORV/PyT）：
  - step0：所有类别 0.998–1.003（一致）
  - step1：embed 1.022、ln1 1.024、attn.latent_norm 1.023、kv_down 1.028、v_down 1.012、router 0.958、attn.q_norm 1.035、attn.k_norm 1.137（但 k_norm/q_norm/gate 的 step0 值极小 → 值匹配对这类小梯度不可靠，1.137 不能当结论）。
- **结论：需要先拿到「gdump index → 参数名」的权威映射**（v3_pretrain 的 `params` 顺序 / 在 dump 时同时写名字），才能做可靠的 step1 逐参数归因。
- 下一步：在 ORV 的 `_dump_grad_norms`（或现成 param 列表）补名字输出（改代码），V100 同初值跑 2 步 dump → 精确配到 PyT 名字（PyT 的 sorted-MoE 专家顺序与 ORV 不同，需按值/序号对齐）。

## 证据
- V100：`D:\orv_r133\_r183_prof.out`、`_r183_prof/`、`_r182_orv_amp_gemm_timing/`；本机：`_r52_5090/r183_gdump_analysis.py`、`r183_gdump_match_by_value.py`


## R183 补：gdump 现在带参数名（已 V100 实测）

- 代码：`v3_pretrain._dump_grad_norms(params, path, names=None)` → 输出 `{"n", "rows", "names"}`；调用点传 `names=param_names(P)`。
  本地小配置验证：`param_names(P)`（param_slots 顺序）与 `CLI.params_of(P)` **numel 全对齐**（35/35）。
- V100 实测（满配置 `--amp off` 1 步，`TG_DP_DUMP_GRADS=...\g ` → 文件 `g .rank0.step0`）：
  1090 条，`names` 存在（`['emb','ln_f','head','layers.0.ln1',...,'layers.0.W2.8',...]`），
  sqrt(sum(rows)) = **0.820326** = step0 gnorm 0.820 ✓ → 名称/行顺序可信。
- 下一步：`FP.map_weights/set_orv` 造 ORV 的 PyT-init checkpoint → `--init-from` → V100 同初值 2 步 dump（带名字）
  + PyT 侧同初值 dump（需在 V100 的 `train_v3.py` 加 `TG_PYT_DUMP_GRADS` 钩子）→ 精确逐参数 step1 归因。


## R187 补：TG_LAUNCH_STATS 全量 kernel 发射计数（V100 amp gemm，B4×accum2，1 步）

`TG_LAUNCH_STATS=1 TG_LAUNCH_TRACE=1`（`_r187_launchstats/run.log`）：**total=128,238 launches / 步**（accum=2 → 64,119/微步）：

| kernel | count | 占比 |
|---|---:|---:|
| cast_f16_to_f32 | 35,408 | 27.6% |
| cast_f32_to_f16 | 32,475 | 25.3% |
| ewise_scale_v4 | 14,733 | 11.5% |
| ewise_add_v4 | 13,890 | 10.8% |
| transpose2d | 2,720 | 2.1% |
| cat_place | 2,512 | 2.0% |
| index_gather8 | 2,510 | 2.0% |
| gather_rows | 2,350 | 1.8% |
| mul_bcast8 | 2,236 | 1.7% |
| cast2_f32_to_f16 | 1,810 | 1.4% |
| scatter_add_rows | 1,272 | 1.0% |
| cat_extract | 1,104 | 0.9% |
| situ_glu_fwd | 1,088 | 0.8% |
| ewise_mul_v4 | 1,040 | 0.8% |
| index_scatter_add8 | 1,034 | 0.8% |

- **cast 家族 = 67,883 次 = 53% 的 launch** → AMP gemm 的收益被 cast 吃掉（提速 1.365× vs PyT 1.67×）。
  机制：`_sgemm_f16` 只缓存**权重** fp16 影子（`pinned` + `_cast_f16_cached`，903 次），**激活每次现 cast**
  （`_cast_flat_ptr_into`/`_cast2_flat_ptr_into`）；同一条激活（如 attn 的 x 用于 q/k/v…）被重复 cast。
- trace 前 50k 的 top 站点：`_cast_flat_ptr_into<-_sgemm_f16<-_sgemm<-gemm_nt` 3430；`cast_f16_to_f32<-_f16_add<-_newton_schulz5_gpu_fp16` 2654 + 1991×3 + 1327×2（**Newton–Schulz 里也大量 cast**）；
  `add<-_acc<-bw<-_backward_cuda` 2598；`gather_rows<-index_select<-moe_dispatch_orv<-moe_topk_orv` 1884；`situ_glu<-situ_gate_orv` 1024；`index_gather<-_getitem_cuda<-__getitem__<-moe_dispatch_orv` 1024；`cat_place<-_cat_cuda` 1024。
- 另：`ewise_scale_v4` 14.7k（`scale`/`scale_inplace`）与 `ewise_add_v4` 13.9k（`add`）来自 autograd 的逐节点梯度累积/缩放。
- 结论：下一步 speed 优化应从 **减少 cast launch**（激活 cast 缓存/合并、NS 的 cast 链）与 **减少逐节点 add/scale**（grad 累积融合）下手；`TG_LAUNCH_LEAN` 历史上只有 −1.3%（默认关），不是大头。
