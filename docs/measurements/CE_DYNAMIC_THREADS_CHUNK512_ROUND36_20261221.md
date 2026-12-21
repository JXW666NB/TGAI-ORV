# Round 36：CE 动态线程数 + `reduction='sum'`；1.5B **seq1024** 2-step（`ce_chunk=512` + `grad_ckpt=1` + sorted，strict fp32）

> 本轮目标：闭合生产配方最后两个形状/语义差：`seq1024` 上的 CE 归约与 `ce_chunk=512`
> （PyT `model_v3.py` 的 chunk 循环是 **per-chunk reduction='sum'，最后 tot/nvalid**；
> 旧 ORV `_chunked_ce` 是 per-chunk mean × nc/nvalid 再相加，舍入顺序不同）。
> 同时修掉大 N（>512）时 ORV 固定 32 线程与 PyTorch `nll_loss_threads(nframe)` 不一致。
>
> 证据：`docs/measurements/parity_20261221/r36_ce_reduction_raw.txt`、
> `r36_15b_seq1024_ckpt_ce512_raw.txt`；脚本：`ce_reduction_probe.py`、
> `parity_15b_seq1024_ckpt.py`；V100 备份 `__init__.py.bak_r36_ce`、`v3_pretrain.py.bak_r36_ce`。

## 1. PyTorch 2.6 实测：nll_loss 线程数随 nframe 变、chunk 用 sum

- 源码 `aten/src/ATen/native/cuda/Loss.cu`：
  `nll_loss_threads(nframe) = clamp(1 << round(log2(nframe/16)), 32, 1024)`；
  installed torch 2.6 + V100 实测（固定随机 logits、CPU 复算）：
  - N=128/511/512 → 32 threads；N=1023/1024 → **64**；N=4096 → **256**；
  - 32 线程时 **串行** total（0..31）与 torch `mean`/`sum` 逐位一致（tree 求和≠torch 2.6）；
  - N=1023/1024/4096：固定 32 线程的串行 mean 与 torch 差 9.5e-7~1.43e-6；sum 差 1.46e-3~ 量级
    ⇒ 旧 ORV CE 在 >512 行（seq1024 / 大 N）不精确。
- PyT `model_v3.py` `ce_chunk=512` 分支（L1484-1496）：
  ```
  tot = x.new_zeros(())
  for s0 in range(0, SL, 512):
      lg = lm_head(xc[:, s0:s1, :]).reshape(-1, V)
      tot = tot + F.cross_entropy(lg, lc[:, s0:s1].reshape(-1), ignore_index=-100, reduction='sum')
  loss = tot / max(1, nvalid)
  ```
  每个 chunk nframe=512 或 511 → 32 threads；`reduction='sum'` 不做 per-thread 除法；
  chunk 的 sum 逐个 fp32 相加，最后 true division 一次。

## 2. ORV 修复（`__init__.py`, `v3_pretrain.py`）

1. `_cross_entropy_cuda_numpy(..., reduction='mean')`：
   - `nt = clamp(1 << round(log2(n/16)), 32, 1024)`（Python `floor(log2+0.5)`，避开模块里被张量 API
     遮蔽的 `max`）；
   - `acc = zeros(nt)`；每 chunk 取 `chunk` 为 `nt` 的倍数（默认 256，nt>256 时取 nt）；
     `k=ceil(r/nt)`，`mat` 形状 `(k,nt)` 按 tid 步进累加；最后按 `0..nt-1` 串行求 total；
   - `reduction='sum'`：`val=total`，backward `dl = p * scale`；`mean`：`val=total/nvalid`，
     `dl = p * (scale/nvalid)`（ignore 行仍为 0）。
2. `_cross_entropy_cuda` / `T.functional.cross_entropy` 增加 `reduction='mean'|'sum'`
   （PyTorch 同名 API 风格）；CPU `_cross_entropy_cpu` 同步支持 sum（近似；GPU 精确路径为主）。
3. `_chunked_ce(chunk)` 改为 PyTorch 逐字语义：每 chunk 调
   `T.functional.cross_entropy(..., ignore_index=-100, reduction='sum')`（经 `_checkpoint_layer`），
   chunk sum 依次相加，最后 `loss / float(max(1,nvalid))`（true division）。
4. 小模型 / CE 单测：`tests/test_chunked_ce.py` **4 passed**；13 文件 **77 passed, 1 failed**
   （无关 `test_schedule_cfg_and_resume_check`）。

## 3. CE 单算子对拍（`ce_reduction_probe.py` → `r36_ce_reduction_raw.txt`）

同 logits（torch 与 ORV 同一份），V=1024：

| N | mean loss_abs (rel) | mean grad max_rel | sum loss_abs (rel) | sum grad max_rel |
|---:|---:|---:|---:|---:|
| 128 | 0 (0) | 8.38e-9 | 0 (0) | 8.38e-9 |
| 511 | 0 (0) | 1.190e-7 | 0 (0) | 1.118e-8 |
| 512 | 4.77e-7 (6.37e-8) | 5.96e-8 | 2.44e-4 (6.37e-8) | 5.96e-8 |
| 1023 | 9.54e-7 (1.287e-7) | 1.191e-7 | 9.77e-4 (1.288e-7) | 5.96e-8 |
| 1024 | 1.431e-6 (1.921e-7) | 5.96e-8 | 1.465e-3 (1.921e-7) | 5.96e-8 |
| 4096 | 4.77e-7 (6.39e-8) | 5.96e-8 | 1.953e-3 (6.39e-8) | 5.96e-8 |

- mean/sum loss rel 均在 0~1.9e-7（≤1 ulp 级）；grad max_rel ≤1.2e-7。
- `ce_chunk=512 + ignore_index=-100`（N=1023, 10% ignore, nvalid=919）：
  ORV `_chunked_ce` vs PyT 手动 chunk-sum 循环：**loss_abs 0.0**，
  `gx_max_rel 1.1996e-7`，`gh_max_rel 1.4359e-7`。
- 对比修复前：固定 32 线程对 N=1023/1024/4096 mean 与 torch 差 ~1e-6，sum 差 ~1e-3 量级；
  现在 N>512 也进入 ≤2e-7 相对误差。

## 4. 1.5B **seq1024** 2-step（`parity_15b_seq1024_ckpt.py`，B=1，`ce_chunk=512`，`grad_ckpt=1`，PyT sorted，fp32 NS/state）

| step | PyT loss_ce | ORV loss_ce | PyT/ORV aux | PyT total | ORV total | total rel | PyT gnorm | ORV gnorm | gnorm rel |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 11.697054862976074 | 11.697053499519825 | .027573997154831886 / .027573995292186737 | 11.724628448486328 | 11.724627494812012 | **8.14e-8** | 8.68535327911377 | 8.685345059986687 | **9.46e-7** |
| 1 | 11.510320663452148 | 11.510321233421564 | .02877845987677574 / **.02877845987677574** | 11.539098739624023 | 11.53909969329834 | **8.26e-8** | 7.291643142700195 | 7.291642397885581 | **1.02e-7** |

2 步后权重（1090 全匹配，无 missing）：

| 类别 | max_abs | max_rel | mean_eq |
|---|---:|---:|---:|
| embed.weight | 9.007e-5 | 8.117e-4 | 43.9% |
| norm | 2.980e-6 | 2.977e-6 | 94.7% |
| ffn | 6.890e-5 | 6.550e-4 | 3.41% |
| attn | 3.562e-5 | 3.565e-4 | 35.5% |
| attn_res | 4.591e-6 | 5.647e-5 | 64.3% |
| 全部 | **9.007e-5** | **8.117e-4** | 14.02% |

- worst：embed 9.01e-5；`layers.15.ffn.experts.15.w3` 6.89e-5、`...12.w3` 5.44e-5、
  `layers.13...experts.10.w3` 5.53e-5、`layers.0.attn.q_proj` 3.56e-5（seq1024 8× tokens，
  ffn 单参绝对差比 seq128 大，但相对误差 6.6e-4，仍为上游梯度差经更新放大）。
- **耗时**：PyT fwd+bwd step0 1.078s / step1 0.750s；ORV step0 **3.281s** / step1 **3.110s**
  （ORV chunked CE 目前是 numpy 32-thread D2H/H2D，512×96000 每块；比 PyT 慢 ~2.2–4.2s/步）；
  optimizer 3.78/3.56s（PyT） vs 4.25/4.09s（ORV）；总探针 95.2s。
- PyT 峰值 allocated **18.68 GB**（低负载 B1 seq1024，grad_ckpt+ce_chunk512）。
- 说明：本轮 seq1024 是**低负载**（B=1）但对齐了生产 seq、ce_chunk512、grad_ckpt、sorted、
  strict fp32 NS/state；满 B4×accum48 仍留最终验收。

## 5. 结论 / 限制

1. ORV CE 现在覆盖 PyTorch `nll_loss_threads` 动态线程数与 `reduction='sum'`；
   `ce_chunk=512` 的 chunk 循环语义与 PyT 逐字对齐（ignore loss 逐位、梯度 ~1e-7）。
2. 1.5B seq1024 2-step：loss_total rel 8.1e-8 / 8.3e-8、gnorm rel 9.5e-7 / 1.02e-7；
   2 步权重 max_rel 8.12e-4（embed），为目前 1.5B 多步最好一次。
3. 未覆盖：满配置 B4×48、fp16 NS/state 生产噪声、AMP fp16 autocast+GradScaler；
   ORV chunked CE 的 numpy 路径速度是生产 seq1024 的明显性能瓶颈（待 CUDA 化）。
