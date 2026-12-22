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
| `T.group_norm(x,num_groups,weight,bias,eps)` / `T.nn.functional.group_norm` / `T.nn.GroupNorm(G,C,eps,affine)` | `torch.nn.functional.group_norm` / `torch.nn.GroupNorm` | **verified-cpu**（CUDA 未验证） | `tests/test_group_norm.py` 7 passed | 前向 ≤1e-5 rel；x-grad vs PyT native kernel max_abs ≤1e-5、rel ≤5e-4（native 归约顺序不同），vs 同公式 torch composite max_abs ≤5e-5、rel ≤2e-4；weight/bias grad ≤5e-4；2D/3D/4D/5D、affine True/False、eps 1e-5/1e-3、错误形状均覆盖。实现为纯组合可微算子（reshape→per-(N,G) mean/var→normalize→affine），未新写 CUDA 内核、未在 CUDA 上实测。 |
| `T.tg_save/tg_load/tg_inspect`（工程基础设施，非算子） | `torch.save/torch.load(weights_only=...)` 心态 | safe/PKL CPU 已验证 | `tests/test_tg_archive.py` 7 passed（含毒丸对象/循环引用） | 详见 `docs/TG_DUAL_MODE_GENERAL_OBJECT_20261222.md`；不是逐 bit 兼容 torch；PKL 需显式 allow_objects。 |

## 下一批候选（按前沿架构与扩散/视觉需要排序；尚未实现）

- 注意力/位置：MLA / Gated MLA、KDA（Kimi Delta Attention）、线性注意力/DeltaNet、Mamba-2/SSM；YaRN/LongRoPE/ALiBi RoPE 扩展；通用 SDPA mask/变长/任意 head_dim。
- 归一化/卷积：GroupNorm（已完成 CPU 初版）、Conv3d、ConvTranspose、depthwise/grouped conv、upsample/interpolate、adaLN/AdaLN-Zero、时间/位置嵌入。
- MoE：任意 E/top-k 通用化（当前验证 16/top2）、group-limited routing、aux-free、容量/丢弃、sorted/mask 数学等价（R52 显示二者 gnorm 差 2.5e-4）。
- 序列化/线性代数/FFT：高级索引与布尔 mask、view 零拷贝语义、SVD/eigh、FFT（扩散/音频）；扩散 noise schedule/masked loss/sampler 作为组合层。
- 并行/AMP：autocast 逐算子策略 + GradScaler（M3）；DP/FSDP/ZeRO/TP/PP/CP/Ring/EP（M4）。

## 测试纪律

- 新算子/改语义：必须新增/更新本表 + 对应 `tests/test_*.py`；记录 PyT 版本、shape/dtype、前向与梯度、边界与错误路径。
- 仅 CPU 通过不写 `verified-cuda`；仅小形状通过不写“任意形状支持”；容差要写明理由（native kernel 归约顺序 vs 同公式 composite）。
