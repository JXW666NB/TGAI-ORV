# GO 引擎 fp16 权重补丁（V100 实测 -5.65 GiB / decode +11%）

日期：2026-12-05　目标：`D:\tgai\TGAI-GO-wt`（C 引擎，CUDA 路径）
源文件：`cuda/tgai_cuda.cu` → 本目录 `tgai_cuda_fp16.cu`（完整替换版，非 diff）

## 改了什么

1. 权重字段 `float*` → `__half*`（9 个）：`d_emb_t / d_q_w / d_k_w / d_v_w / d_out_w /
   d_router / d_expert_w1 / d_expert_w2 / d_expert_w3`。
2. 权重上传时 fp32→half（转置+转换一次完成），专家权重分配尺寸同步减半。
3. `gemm_f32` 内部改为 fp16：激活每层 cast 成 half（每槽一个 `d_ahalf` 缓冲），
   再 `cublasGemmEx(FP16×FP16 → FP32 累加, CUBLAS_GEMM_DEFAULT_TENSOR_OP)`；
   **所有调用点文本不变**（B 参数改成 `const void*`）。
4. 每槽上下文用 `thread_local` 的流 + cast 缓冲注入（`tg_gemm_ctx`），支持多槽并发。
5. 标准 SwiGLU FFN 分支（V2.7 不用）保持 fp32，避免不必要改动。

## 构建（V100）

```bat
copy tgai_cuda_fp16.cu  D:\tgai\TGAI-GO-wt\cuda\
copy build_cuda_v100_fp16.bat D:\tgai\TGAI-GO-wt\
cd /d D:\tgai\TGAI-GO-wt
build_cuda_v100_fp16.bat        :: 输出 cpu\build\libtgai_engine_gpu_fp16.dll
```

`build_cuda_v100_fp16.bat` 已处理 V100 环境：MSVC 在 `D:\vs_buildtools`、
vcvars 返回非零但 cl 可用（不中止）。

## 实测（V100-32GB，`TGAI_NB_V2.7.tg`，测试端口 11451）

| 指标 | 基线 DLL（fp32 内部） | fp16 权重 DLL | 变化 |
|---|---:|---:|---:|
| 常驻显存 | 13711 MiB | **8060 MiB** | **−5651 MiB（−41%）** |
| 模型加载 | 27.0 s | 22.6 s | −16% |
| decode（短问答/解释） | 96.0 / 90.4 tok/s | **107.8 / 100.2 tok/s** | +12% / +11% |
| TTFT（流式） | 0.125 / 0.156 s | **0.078 / 0.125 s** | −38% / −20% |
| 确定性输出（temperature=0） | — | 与基线**逐字相同** | 质量无损（这两个 prompt） |

并发（fp16 下 C=1/2/4/6）：聚合吞吐恒 ~98 tok/s、TTFT 线性增长
⇒ 引擎仍是**请求串行**；真正的并发吞吐需要 M1 batched decode
（见 `docs/design/GO_BATCHED_DECODE_SPEC.md`）。

## 回退

产线用回 `D:\tgai\libtgai_engine_gpu.dll` 即可；本补丁只新增 `_fp16.dll`，不改现网文件。

## 已知限制

- fp16 数值：两个确定性 prompt 输出一致；更广的评测（NLL/长文本）尚未做。
- `cast_f32_to_half_kernel` 每层多一次显存往返（激活 cast），但在带宽瓶颈下总帐仍为正收益。
- 仅验证 V100 sm_70；其他卡需重编（`build_cuda_v100_fp16.bat` 默认 sm_70）。
