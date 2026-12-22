# ORV 算子 PyT Parity 矩阵（M2 起步）

> 原则：PyT（本机 torch）为语义 oracle；**先照搬语义/边界并实测，再优化**；未验证的 dtype/设备/边界必须明确标注。
> 本文件先落地首批条目；后续由 `tools/op_parity_matrix.py` 扩充（待实现），矩阵/测试/证据三者对应。

状态口径：
- `verified-cpu`：本机 CPU 上对 PyT 有实测（见测试）；
- `verified-cuda`：在真实 GPU 上对 PyT 实测（当前未做则不写）；
- `unverified`：有实现但未对拍；`missing`：未实现。

## 首批条目

| ORV API | PyT 对应 | 状态 | 测试/证据 | 容差与备注 |
|---|---|---|---|---|
| `T.group_norm(x,num_groups,weight,bias,eps)` / `T.nn.functional.group_norm` / `T.nn.GroupNorm(G,C,eps,affine)` | `torch.nn.functional.group_norm` / `torch.nn.GroupNorm` | **verified-cpu + verified-cuda(V100)** | CPU `tests/test_group_norm.py` 7 passed；V100 `v100_gpu_verify_newops.py` | CPU：前向 ≤1e-5 rel；x-grad vs PyT native kernel max_abs ≤1e-5、rel ≤5e-4，vs 同公式 torch composite max_abs ≤5e-5、rel ≤2e-4；weight/bias grad ≤5e-4；2D–5D、affine、eps、错误形状。**V100 CUDA（torch 2.6.0+cu124）**：4 组 shape 前向 rel 9.4e-8–2.6e-7；x-grad 多数 7e-7–1.4e-6 rel，2D/3D 近零梯度 rel 4.3e-4/1.4e-4 但 abs 6.7e-6/1.7e-6（与 CPU native-kernel 容差一致）；wg/bg rel 1.2e-7–2.7e-7。 |
| `T.conv3d(x,w,bias,stride,padding,dilation,groups)` / `T.nn.functional.conv3d` / `T.nn.Conv3d(...)` | `torch.nn.functional.conv3d` / `torch.nn.Conv3d` | **verified-cpu + verified-cuda(V100, groups=1)** | CPU `tests/test_conv3d.py` 5 passed；V100 `v100_gpu_verify_newops.py` | CPU：前向/x/w/bias 梯度 ≤1e-5 rel；覆盖 stride/padding/dilation 三元组、groups=1/2、bias、kD≥2、模块对拍、错误形状。**V100 CUDA（groups=1）**：3 组配置前向 rel 6.1e-8–1.5e-7、x-grad 8.7e-8–9.9e-8、w-grad 6e-8–2.7e-7。CUDA 上 groups>1 仍沿用 conv2d 限制（明确报错）；**非最优实现**（逐 od/kd 调 conv2d，后需 fused）。 |
| `qwen.rope_inv_freq` / `qwen.rope_tables` 的 **YaRN** scaling（`rope_type="yarn"`） | HuggingFace `transformers.modeling_rope_utils._compute_yarn_parameters` v5.14.1 | **verified-cpu**（表构造；Qwen25 集成 vs HF logits 通过） | `tests/test_yarn_rope.py` 7 passed + `tests/test_rope_scaling.py::test_yarn_rope_matches_transformers` | 5 组 configs（默认、theta=1e6/factor8、beta_fast/slow+explicit attention_factor+truncate=False、mscale/mscale_all_dim、mscale 比值）的 inv_freq 与 HF **逐位相同** (abs=0.0)、attention_factor exact；rope_tables 乘 attention_factor；Qwen25 端到端 logits vs HF Llama <1e-5。**dynamic/mrope 仍明确报错**。 |
| `qwen.rope_inv_freq` / `qwen.rope_tables` 的 **LongRoPE** scaling（`rope_type="longrope"`） | HuggingFace `transformers.modeling_rope_utils._compute_longrope_parameters` | **verified-cpu** | `tests/test_longrope_rope.py` 15 passed + `tests/test_rope_scaling.py` | 3 组 configs（默认 factor=8、theta=1e6/factor=16+显式 attention_factor、factor=1）× 5 个 seq_len（None/1024/4096/4097/16384）：short/long_factor 切换正确，inv_freq vs HF atol≤1e-7、attention_factor≤1e-12；rope_tables 乘 attention factor 并逐位对公式；缺少 original_len/short/long_factor 或长度≠head_dim/2 明确报错。 |
| `qwen.alibi_slopes(n_heads)` / `qwen.alibi_bias(seq_len,n_heads,causal=True,fut=-1e9)` | HuggingFace BLOOM `build_alibi_tensor`（slopes）+ 因果距离 bias 自检公式 | **verified-cpu + verified-cuda(V100)** | `tests/test_alibi.py` 11 passed；V100 `v100_gpu_verify_alibi.py` | slopes 对 HF BLOOM：n_heads=1/2/3/4/6/8/12/16/24 全对（atol≤1e-7，含非 2 次幂顺序）；causal bias [H,S,S] 下三角 `-slope*(i-j)`、上三角 `-1e9`；non-causal 上三角 0；作为 SDPA additive `attn_mask` vs torch CPU 通过，V100 rel **1.40e-7**。**未接 Qwen25/MLA attention**（仅 helper）。 |
| `T.MLA(d_model,n_heads,kv_lora_rank,q_lora_rank,qk_nope_head_dim,qk_rope_head_dim,v_head_dim,out_dim,rope_theta,...,gated=False,sink=False)`（DeepSeek 风格 latent attention block） | 自写 torch 参考镜像（`tests/test_mla.py::torch_mla`；同一权重、torch SDPA causal 或 manual sink attention） | **verified-cpu + verified-cuda(V100)** | CPU `tests/test_mla.py` 5 passed；V100 `v100_gpu_verify_mla.py` | 低秩 Q（`q_lora_rank=8` 或 None）、低秩 KV（`kv_lora_rank=6`→per-head nope+v）、共享 qk_rope（half-split RoPE）、causal SDPA、out_proj。`gated=True` 加 sigmoid 输出门 `W_gate`；`sink=True` 加 per-head 可学习 sink logit（计入 softmax 分母、value 贡献为 0；走 manual attention）。CPU：前向/x-grad ≤2e-5，全部权重梯度 ≤2e-4（4 组 config 含 gated/sink）。**V100 CUDA**：q_lora=8/None fwd_rel 1.06e-7、xgrad_rel 6.29e-7/4.95e-7；gated fwd 9.92e-8 / xgrad 3.24e-7 / W_gate grad 2.27e-7；sink fwd **1.18e-7** / xgrad **4.19e-7** / sink_logits grad **1.83e-7**。**参考 block，非 fused kernel；未接 V3；manual sink 未做 kernel 优化。** |
| `T.interpolate` / `T.nn.functional.interpolate` / `T.nn.Upsample`（`nearest`、`nearest-exact`、`linear`、`bilinear`、`trilinear`；3D–5D） | `torch.nn.functional.interpolate` / `torch.nn.Upsample` | **verified-cpu + verified-cuda(V100)** | CPU `tests/test_interpolate.py` **23 passed**；V100 `v100_gpu_verify_newops.py` + `v100_gpu_verify_interp_linear.py` | CPU：nearest 前向/x 梯度逐位相等；linear/bilinear/trilinear（align_corners True/False、size/scale_factor、recompute）rel≤2e-5；`nn.Upsample`；错误参数明确报错。**V100 CUDA**：nearest 6 组 rel=0.0；linear/bilinear/trilinear 9 组 fwd_rel 1.3e-7–4.1e-7、xgrad_rel 8.2e-8–2.9e-7（全部 OK）。**bicubic/area 未实现且显式报错**。实现：扁平 gather 索引 → `gather_flat`；linear 用 2^nd corner 加权和（非最优，先对拍）。 |
| `T.pad(x, pad, mode=..., value=None)`（constant/reflect/replicate/circular） / `T.nn.functional.pad` | `torch.nn.functional.pad` | **verified-cpu + verified-cuda(V100)** | CPU `tests/test_pad.py` 15 passed；V100 `v100_gpu_verify_pad.py` | CPU：2D–5D、constant（含负 padding 裁剪与非零 value）、reflect/replicate/circular、前向与 x 梯度 rel≤1e-6；V100 8 组**前向与 x 梯度均 rel=0.0（逐位相等）**。支持任意维（trailing dims）；constant 支持负 padding，其他模式负 padding 显式报错；reflect 要求 pad < dim。实现：flat gather + float mask（可微）。 |
| `T.conv_transpose2d(x,w,bias,stride,padding,output_padding,groups,dilation)` / `T.nn.functional.conv_transpose2d` / `T.nn.ConvTranspose2d(...)` | `torch.nn.functional.conv_transpose2d` / `torch.nn.ConvTranspose2d` | **verified-cpu + verified-cuda(V100)** | CPU `tests/test_conv_transpose2d.py` 7 passed；V100 `v100_gpu_verify_convtranspose.py` | CPU：5 组配置（stride 1/2/3、padding、output_padding、dilation、groups=1/2、bias）前向/x/w/bias 梯度 ≤1e-5 rel；模块对拍；错误 output_padding/groups/维度报错。**V100 CUDA**：同 5 组全部 OK；fwd、wgrad、bgrad **rel=0.0**，xgrad 0–8.9e-8（gather 累加顺序）。实现：dense gather columns + matmul（gather_flat），**非最优**（OH*OW*kH*kW 大矩阵），先对拍。 |
| `T.tg_save/tg_load/tg_inspect`（工程基础设施，非算子） | `torch.save/torch.load(weights_only=...)` 心态 | safe/PKL CPU 已验证 | `tests/test_tg_archive.py` 7 passed（含毒丸对象/循环引用） | 详见 `docs/TG_DUAL_MODE_GENERAL_OBJECT_20261222.md`；不是逐 bit 兼容 torch；PKL 需显式 allow_objects。 |

## 下一批候选（按前沿架构与扩散/视觉需要排序；尚未实现）

- 注意力/位置：**YaRN / LongRoPE / MLA 基础块 + 可选 sigmoid 输出门 + optional attention sink / ALiBi helper 已完成**；更完整的 Gated MLA 结构、KDA（Kimi Delta Attention）、线性注意力/DeltaNet、Mamba-2/SSM、变长 SDPA、任意 head_dim 待做。
- 归一化/卷积/上采样：GroupNorm / Conv3d / interpolate（nearest/nearest-exact）已完成 CPU 初版；ConvTranspose、bilinear/bicubic/area、adaLN/AdaLN-Zero、时间/位置嵌入待做。
- MoE：任意 E/top-k 通用化（当前验证 16/top2）、group-limited routing、aux-free、容量/丢弃、sorted/mask 数学等价（R52 显示二者 gnorm 差 2.5e-4）。
- 序列化/线性代数/FFT：高级索引与布尔 mask、view 零拷贝语义、SVD/eigh、FFT（扩散/音频）；扩散 noise schedule/masked loss/sampler 作为组合层。
- 并行/AMP：autocast 逐算子策略 + GradScaler（M3）；DP/FSDP/ZeRO/TP/PP/CP/Ring/EP（M4）。

## 测试纪律

- 新算子/改语义：必须新增/更新本表 + 对应 `tests/test_*.py`；记录 PyT 版本、shape/dtype、前向与梯度、边界与错误路径。
- 仅 CPU 通过不写 `verified-cuda`；仅小形状通过不写“任意形状支持”；容差要写明理由（native kernel 归约顺序 vs 同公式 composite）。
