# `.TG` 双模化：通用对象序列化 + 推理引擎模型容器（设计任务书）

> 用户定调（2026-12-22）：`.TG` 必须同时是
> ① **通用对象序列化格式**（`state_dict`、整个模型、优化器状态、超参、任意 Python 对象）；
> ② **推理引擎专用模型容器**（TGAI GO 可直接加载、安全、可 mmap，向后兼容 TG4）；
> 且支持转 **GGUF / HF**。本文是设计与验收任务书；状态以代码/测试为准，**不是已实现声明**。

## 0. 现状（读代码得到的事实）

- `.TG` 当前主体是 **TG4**：`python/tgai_go/tg4.py`：
  - magic `0x00344754`（`b"TG4\0"`）、128B 头、section table、`TOK` 词表、`NAM` 名字表、`WGT` 权重、`ARC` 架构扩展、`TRAIN` 训练 JSON、`OPT`（类型已预留）、`HASH`。
  - 读端 `TG4` mmap 按名取张量；**不认识的 section 直接跳过**（天然可扩展）；
  - `write_tg4` / `write_tg4_stream` 支持 `tok/arc/train`；目前**没有** `OBJ` 任意对象区、没有真正写 `OPT`、无通用对象图。
- `tgai_go.train.save/load` 是另一套：`pickle` 的 `{"__tgai_save__":1,"obj":...}`；与 `.TG`/TG4 无关，也不能被推理引擎读；安全边界未分 safe/objects。
- `docs/TG_V4_FORMAT.md` 已经明确：V4 的设计目标包含“可承载训练态（TRAIN/OPT）、自描述、可 mmap、未知 section 可跳过”。
- 转换：`.TG`→GGUF 有工具；TG4⇄PyT 权重/缓存有 `interop`/`export` 与 `write_tg4_stream`；HF 目录⇄ORV 仅部分（`checkpoints.load_safetensors_dir` 等）。

**所以不是从零造新格式**：正确路线是**扩展 TG4 的 section 表 + 统一 `tg_save/tg_load` API + 安全模式**，而非另起一个与推理不兼容的 `.pt` 风格文件。

## 1. 目标语义（对标 `torch.save/load`，同时保持推理容器安全）

| `torch.save/load` 能力 | `.TG` 目标 |
|---|---|
| `state_dict`（OrderedDict[str, Tensor]） | 安全对象区可无 pickle 存储（manifest + tensor blobs），`allow_objects=False` 可读 |
| 整个模型 / nn.Module | 支持保存与恢复 ORV 模型结构描述 + 权重；权重可同时作为 TGModel 给 GO 推理 |
| 优化器状态 / scheduler / RNG / data cursor | `OPT` + `TRAIN`/`OBJ`；同一 `.TG` 或 separate `weights-only` 导出 |
| 任意 Python 对象（dataclass/dict/list/tuple/自定义类/共享引用/循环） | `PKL` 区（pickle）；**必须显式 `allow_objects=True` 才反序列化**；与 `torch.load(weights_only=False)` 同级信任边界 |
| `weights_only=True` 安全加载 | 默认 safe：不 unpickle；只解析 `WGT/NAM/ARC/TOK` 与 safe `OBJ` 基础类型；遇到 `PKL` 报清晰错误 |
| `map_location` | 加载到 CPU/CUDA；TG4 原生是 mmap→numpy→ORV，按需；设备选择在 API 层 |
| 懒加载 / 部分加载 | TG4 已按名 mmap；`state_dict` 可按 key 懒取、`strict=False`、prefix |
| 元数据/超参 | `ARC/OBJ` 内 JSON（可空）；`META`（聊天模板等）沿用/新增 section |
| 转换 GGUF/HF | `TGModel`（TG4）→ GGUF；→ HF(directory: safetensors+config.json+tokenizer files)；反向读 HF/GGUF→TGModel |

## 2. 格式扩展（向后兼容；不改现有头字段）

TG4 section table 已允许新增类型；**不改变现有 1..7 的含义**：

| section id | 名 | 内容 | 谁读 |
|---:|---|---|---|
| 1–7（现有） | TOK/NAM/WGT/ARC/TRAIN/OPT/HASH | 不改 | TG4 读端/GO |
| 8（新增） | `OBJ` | **safe 对象图**：JSON manifest + 标量/基础类型 + 张量引用（引用 WGT/NAM 名或内嵌按名张量）；支持 dict/list/tuple/OrderedDict/str/int/float/bool/None/np scalar/ndarray/ORV Tensor；共享引用用对象 id 表；循环引用支持 | `TG4`/`tg_load(weights_only=True)` |
| 9（新增） | `PKL` | 任意 Python 对象图 `pickle` 字节（可 zlib 压缩）；manifest 标明 `requires_objects=True`、python/版本、对象顶层类型提示（仅提示） | 仅 `tg_load(..., allow_objects=True)` |
| 6（现有，落地） | `OPT` | 优化器状态：manifest `{kind:"optimizer", class, state_keys, param_map}` + 张量 blob（可引用 `NAM`/`WGT` 名；m/v、step、参数 id 映射）；数值用现有 dtype 语汇 | 训练 resume；safe 可读（无 pickle） |
| 10（可选） | `HFCONF` | 仅转换用元信息（HF config/arch 差异、dtype map；不含必需权重） | 转换工具；推理可忽略 |

安全规则：
1. **safe 加载永不 unpickle**：`PKL` 存在且未显式 `allow_objects=True` → 直接 `TypeError`（不先探测/反序列化）；`OBJ` 用 JSON 解析 + 白名单结构，禁止 `__reduce__`、类实例、eval。
2. 推理/GO 只走 `TGModel`（TG4 安全区）；未知 section 跳过；`PKL/OBJ` 不参与推理。
3. `OPT/TRAIN/HASH` 各自 crc32（TG4 section table 已有）；错误信息必须指出 section 名+长度/偏移；截断/超界/坏 crc 拒绝，不静默。
4. 任意对象（`allow_objects=True`）等价于执行文件内代码——文档和 API 名称必须明确警告（与 torch.load 一致）；不得默认打开。

## 3. API 任务（统一入口，保留旧调用）

```python
from tgai_go.train import tg_save, tg_load, tg_inspect

# 通用对象（任意对象需显式 allow_objects=True 才能恢复）
tg_save(path, obj, *, allow_objects=None, metadata=None)
    # allow_objects=None：纯张量 state_dict → safe OBJ；含非基础类型 → 自动 PKL 且标记 requires_objects
    # allow_objects=True：强制 PKL（与 torch.save 同语义）
tg_load(path, *, weights_only=True, allow_objects=False, map_location=None, strict=True)
    # weights_only=True/allow_objects=False：遇到 PKL 直接报错
tg_inspect(path) -> {"format":"TG4","sections":[...],"requires_objects":bool,"meta":...}

# 推理/模型容器（已有能力保留）
TGModel = 现有 TG4；tg_export_gguf(path, out); tg_export_hf(path, out_dir)
tg_load_model(path) -> 权重 dict + cfg (+tokenizer)
```

- 已有 `tgai_go.train.save/load` 暂保留为 legacy pickle；文档标注“不是 .TG”；新代码一律 `tg_save/tg_load`。后续可把 legacy save 写成 TG4+PKL 并兼容读旧 pickle。
- `write_tg4`/`write_tg4_stream` 增加 `extra_sections=[(typ, bytes), ...]`；`TG4.raw_section(typ)`。旧版本 reader 会自动跳过新增 section（已验证设计如此）；需回归 TG4 现有文件 & GO。

## 4. 验收（每项必须实测，含错误路径）

1. **TG4 向后兼容**：现有 `.TG`/`weights.tg` 读回逐张量相同；`TG4.names/get/sections` 不变；未知 section 跳过。
2. **state_dict roundtrip**（safe）：fp32/fp16/int8/bf16、标量/0 维、空张量、非连续、大张量>1 chunk；逐位 equal；键顺序保留（OrderedDict）。
3. **任意对象**：dict/list/tuple/dataclass/自定义类/共享引用/循环引用/`None`/bytes/日期等；roundtrip；safe 模式拒绝且不触发 `__reduce__`（可用“毒丸对象”断言其代码未执行）。
4. **模型/优化器**：保存 ORV V3 模型 + AdamW/Muon 状态，恢复后继续训练 2 步与不断点一致（loss/gnorm 对照）；`weights_only` 只导出推理权重（GO 可加载）。
5. **HF/GGUF 转换**：TGModel→HF 目录→重载逐位；TGModel→GGUF 与现有工具一致（可读/生成冒烟）；HF→TGModel 覆盖 tiny + 1.5B 配置。
6. **安全/健壮**：截断文件、损坏 crc、高版本、缺 section、`PKL` 拒绝、超长长度/负偏移、zip-bomb 大小限制（合理阈值）→清晰错误。
7. **文档**：`docs/TG_V4_GENERAL_OBJECT.md` 或更新 `TG_V4_FORMAT.md`：格式表、信任模型、API、迁移/兼容。

## 5. 实施顺序（最小步，可回退）

1. `tg4.py`：`extra_sections` writer 参数 + `TG4.raw_section`/`has_section` + section 常量；tests（旧 TG4 回归）。
2. `tg_archive.py`：`tg_save/tg_load/tg_inspect`：先 `state_dict` safe → 任意对象 PKL → 模型/优化器；safe/objects 分派与安全测试。
3. `tg_export_hf` / `tg_export_gguf` / `load_hf` 桥。
4. 集成 ORV `ckpt.save_checkpoint`：单文件 TGArchive（weights+optimizer+train state）可选；旧多文件 checkpoint 兼容读；GO 用 `weights_only` 导出。
5. 文档/CHANGELOG/版本（是否发 PyPI 由用户定）。

## 6. 与路线其它部分的关系

- 这是 `docs/ROADMAP_PRODUCTION_PARITY_20261222.md` 的 M1（通用序列化）。
- 通用算子库/真 AMP/并行的优先级不因本任务改变；`.TG` 双模是生产力工具的基础设施。
- 后端抽象约束：存档格式属于格式层，不依赖 CUDA；文件读写在 CPU；tensor 解码按 dtype 通用。

## 7. 实现进度（2026-12-22）

- [x] `tg4.py`：`SEC_OBJ=8` / `SEC_PICKLE=9` 常量；`write_tg4`/`write_tg4_stream(..., extra_sections=...)`；`TG4.raw_section/has_section`；旧 TG4 兼容（`tests/test_tg4_extra_sections.py` 4 passed）。
- [x] `python/tgai_go/train/tg_archive.py`（并由 `tgai_go.train` 导出 `tg_save/tg_load/tg_inspect`）：
  - safe `OBJ` 编码（dict/OrderedDict/list/tuple/标量/bytes/ndarray/ORV Tensor→ndarray，float 按 IEEE bits 保 NaN/Inf）；不调用 pickle；
  - 自动/显式 `PKL` 任意对象（循环/共享引用由 pickle 保持）；`tg_load` 默认 `weights_only=True, allow_objects=False`，遇 PKL 先拒绝、绝不 unpickle；`allow_objects=True` 才恢复；
  - `tg_inspect` 无需解析对象/不 unpickle，返回 sections/mode/requires_objects/metadata；
  - 普通 TG4 模型文件仍读作模型，不会被误当 TGArchive；
  - 测试 `tests/test_tg_archive.py` + `test_tg4_extra_sections.py`：本机 **11 passed**（含毒丸对象验证 safe 加载不执行 `__reduce__`、`__reduce__` 仅在显式 allow 后触发）。
- [ ] **尚未做**：`SEC_OPT` 真正写优化器状态（当前 optimizer 打包为 PKL 或 safe 嵌套对象）；`ckpt.save_checkpoint` 单文件迁移；HF qwen3/更全验收；~~TGArchive→`.pt` 互转~~（**R191 已做**：`tg_pt.py` `tg_to_pt`/`pt_to_tg`，4 测）；ORV Tensor 带 requires_grad 的“整模型”封装（当前只保存其数值 ndarray）。
- [x] 安全边界（R55）：OBJ 编码/解码递归深度上限 64、节点数 2,000,000、单数组 8 GiB、总 blob 32 GiB、manifest 64 MiB；损坏/越界 node、数组 shape/byte 长度不匹配、非法 dtype、截断/坏 magic 统一 `TGArchiveError`（`tests/test_tg_archive_limits.py` 6 passed）。`map_location` 仍仅支持 None/'cpu'。
- [x] 2026-12-22 增补 `python/tgai_go/train/tg_bridge.py`（`tgai_go.train` 导出）：
  - `tg_export_safetensors(tg_path, out_path, map_names=False, metadata=None)`：纯 numpy safetensors 写出（无强制 safetensors 依赖）；通用保留 TG4 tensor 名；测试 roundtrip。
  - `tg_export_hf_dir(tg_path, out_dir, eps=None, rope_scaling=None, max_layers=None)`：dense **Llama / Qwen2 / Qwen3** 端到端通过 `AutoModelForCausalLM.from_pretrained` 并 logits rel ≤1e-5（各 1 个 tiny 模型；覆盖 QKV bias / head_dim / q_norm+k_norm）；**MoE/非 dense tensor 明确拒绝**（不静默丢权重）；`tests/test_tg_hf_export.py` 5 passed。
  - **已知限制**：旧 TG4 文件 ARC 可能无 `eps`/`rope_scaling`（新写入已补；load_tg 默认 1e-6；可显式传 `eps=`/`rope_scaling=`）；GGUF 导出仍未实现；尚未从 ORV 训练 checkpoint 端到端验证（当前用 HF→TG4 构造的测试夹具）。
- [x] 2026-12-22 追加：`export.save_tg(..., arc=...)` 与 `ckpt.save_checkpoint` 现在把 `cfg["eps"]` / `cfg["rope_scaling"]` 写入 TG4 `ARC`；`tg_export_hf_dir` 优先从 `ARC` 读 `eps`/`rope_scaling`（显式参数仍可覆盖）。`tests/test_tg_hf_export.py::test_tg_to_hf_dir_llama_loads_and_matches_logits` 现在不传 `eps=`、由 ARC 的 1e-5 恢复并 logits ≤1e-5；默认仍 1e-6 兼容旧 TG4。
- [x] 2026-12-22 追加：**Qwen3 q_norm/k_norm** tiny 模型端到端验证通过（logits rel=0.0）；`tests/test_tg_hf_export.py` 5 passed（Llama/Qwen2/Qwen3 + safetensors roundtrip + MoE 拒绝）。
- [x] 2026-12-22 追加：**`tg_export_gguf(tg_path, out_path, ..., dtype="f32"|"f16"|"q8_0")`**（`tg_bridge.py`）：dense Llama/Qwen2/Qwen3 → GGUF v3；f32 全 F32；f16 为混合精度（**norm/bias 保 F32，其余 F16**，file_type=1；全 F16 会让 llama.cpp CUDA 崩在 binbcast assert）；q8_0 为 Q8_0 块量化（norm/bias F32，其余 2D 权重 Q8_0，file_type=7；F32 93,792→F16 48,736→Q8_0 27,616 bytes）；llama.cpp 风格 tensor 名（token_embd / blk.i.attn_q / ffn_gate / ...；weights 来自 load_tg 已反置换 RoPE）；基本 tokenizer 元数据（tokens、merges 转字符串、special ids、token_type、model=gpt2、pre-tokenizer 字段）；MoE/未映射 tensor 明确拒绝。用现有 `tools/gguf_to_tg.py::GGUFReader` roundtrip：21 个 tensor 的 dims/原始数据逐元素一致、metadata/config 正确（`tests/test_tg_gguf_export.py` 5 passed，含 Qwen2 bias、F16 混合、Q8_0）。**V100 真实 llama.cpp 验证**：llama / qwen2（QKV bias）/ qwen3（q/k norm）tiny GGUF 均 `llama-tokenize` RC=0（a/b/c→4/5/6）、`llama-cli` 成功加载并生成 4 token；f32、f16、q8_0 均 RC=0；补 `tokenizer.ggml.pre` 后 pre-tokenizer warning 消失（`docs/measurements/ROUND64_GGUF_LLAMACPP_20261222.md`）。**剩余 warning：ASCII 测试词表缺 newline token；llama-tokenize n_ctx_train 报 0（未定位）；真实 Qwen 词表/merges 未实加载；仅 Q8_0 一种量化。Qwen2/3 的 f16 与 q8_0 也已 V100 llama.cpp 实加载（RC=0；ROUND64 R81）。**
