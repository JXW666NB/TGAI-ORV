# R222 — 5e6 AMP 崩溃：再抓 2 个 traceback + compute-sanitizer 首跑 + 发现 accum=1 也崩

## 1. `noblock5e6`（accum=48）复跑：**崩在 step0 之后的 backward 结尾 sync**

`tools/v100_amp_diag_r221.py noblock5e6`（非 blocking, min_out=5e6, stop 2）：
- step 0 正常：`loss=11.700404 gnorm=0.823 80.025s peak_live=18.48GiB`
- 随后在 step 1 的 backward 崩：

```
(loss * _accum_scale).backward()            v3_pretrain.py:2716
 → _backward_cuda → node._backward → v3_train_cli.py:905  sub.backward(g)   # checkpoint 重算段
 → _backward_cuda → rt.sync()               __init__.py:1610
 → cuCtxSynchronize 失败 rc=700 an illegal memory access was encountered
```
`rt.sync()` 是 `_backward_cuda` 末尾（释放图之后）的同步点 → 真正非法访存发生在该次 backward 内部某处。

## 2. compute-sanitizer 可用 + 首次 memcheck

- V100 上有 `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin\compute-sanitizer.bat`（CUDA Toolkit 12.4）。
- 直接对 accum=48 的 `noblock5e6` 跑 memcheck：**15 分钟连 step0 都没跑完**（比正常 80s 慢 >12×）→ 停掉。
- 为降本加了新 diag 模式 **`noblock5e6_acc1`**（`--accum 1`；同 shape，仅每步 1 个 micro-batch）：
  - sanitizer 下 step0=309.7s / step1=300.5s；losses `[11.69074345, 11.70541191]`；`ERROR SUMMARY: 0 errors`（2 步，无 memcheck 报错）。
  - 非 sanitizer 下：2 步共 38.0s（≈7.5s/步，optimizer 为主）。
- diag 工具加了 `--stop N` 覆盖（长期曝光用）。

## 3. accum=1 长跑（stop 50）：**第 8 步后也崩** → 与 accum 无关

`noblock5e6_acc1 --stop 50`（非 sanitizer）：
- step 0..7 正常（最后一行 step7: loss=11.674968 gnorm=4.884 3.806s, peak_live=17.01GiB）
- → `cuMemcpyDtoHAsync 失败 rc=700`（elapsed 62.0s，lines=51）

traceback：

```
loss.backward() → _backward_cuda → node._backward
 → v3_train_cli.py:822 bw → sub = fn(x)      # checkpoint 重算里的原始图
 → v3_pretrain.py:1327 _one → T.functional.cross_entropy
 → _cross_entropy_cuda → _cross_entropy_cuda_numpy
 → rt.d2h(terms)  (__init__.py:4205) → cuMemcpyDtoHAsync rc=700
```
⇒ **accum=1 同样崩**（第 8 步），之前 accum=48 在 1~6 步崩 ⇒ 不是 accum 相关，是"曝光量/步数"相关（每步崩的概率不小）。

## 4. 当前状态 / 下一步

- 已把 **detached**（`Start-Process` 的 .bat，不受 UU 掉线影响）的长 saniter 跑起来：
  `_r221_diag/run_san_acc1_long.bat` → `compute-sanitizer --tool memcheck ... noblock5e6_acc1 --stop 12 --timeout 3600`
  → `D:\orv_r133\_r221_diag\san_acc1_long.log`（14:17:15 起）。
  若 memcheck 在 ~8 步前抓到 invalid access，日志会给出 kernel 名/地址/大小 → 直接定位。
- 若 12 步没崩（概率存在），下一轮：把 acc1 曝光加大（stop 50）+ memcheck，或改用 `--tool memcheck --check-warpgroup...` 之类；也可在 `_chk` rc=700 时现场 dump pool 台账。
- 尚未修复：仍未找到根因（memcheck 目前 0 错误，样本只有 2 步）。
