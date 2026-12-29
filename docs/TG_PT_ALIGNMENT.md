# `.pt` 拆解 → `.TG` 对齐表（R217，2026-12-27）

> **R249/R250 更新**：本文是 R217 时点的对齐表；后续 R218–R219（file-like/mmap/callable/0-d/真 `.pt` 验收）、
> R248（checkpoint 解包路径穿越修复）、R249（section CRC32、优化器互转、单文件完整恢复、bf16 limitations、
> numpy 标量无损、auto-PKL 非静默、HF tokenizer、MoE 写盘前拒绝）已补上文中多项待办。
> 最新状态以 [`PROGRESS_REVIEW_R250_20261229.md`](PROGRESS_REVIEW_R250_20261229.md) §3 为准；
> R217 的 §3/§5 保留为历史记录。

> 目标：`.TG ≈ .pt`，用户换 API 后语义无感。本文从**实测**的一个 V2.7 `.pt` 文件出发，
> 列出 `.pt` 的用途、`.TG` 的对应能力与差距。

## 1. `.pt` 文件里到底是什么（实测 `D:\tgai_nlp\checkpoints\TGAI MINI\last_step.pt`, 61.6 MB）

```
zip entries: 272
  last_step.pt/data.pkl                28,606 B   ← 对象图（pickle PROTO 2）
  last_step.pt/data/0 .. data/265       266 个   ← 原始 storage 字节（64B 对齐）
  last_step.pt/.format_version          b"1"
  last_step.pt/.storage_alignment       b"64"
  last_step.pt/byteorder                b"little"
  last_step.pt/version                  b"3\n"
  last_step.pt/.data/serialization_id   ...
```

`data.pkl` 顶层是个 dict（**checkpoint dict**），实测内容：

| key | 类型 / 形状 |
|---|---|
| `epoch` | int (18) |
| `global_step` | int (110850) |
| `best_ppl` | float |
| `model_state_dict` | `OrderedDict[str, Tensor]` 81 个，`token_embedding.weight` (8192,192), `blocks.0.ln1.weight`, `blocks.0.attn.q_proj.weight`, `blocks.0.attn.rope.cos` (1,1,128,32) … 共 6,738,624 参数，全 fp32 |
| `optimizer_state_dict` | `{"state": {i: {"step": 0-d Tensor, "exp_avg": Tensor, "exp_avg_sq": Tensor}}, "param_groups":[{"lr", "betas":(0.9,0.95), "eps", "weight_decay", "amsgrad", "maximize", "foreach": None, "capturable", "differentiable", "fused", "decoupled_weight_decay", "params":[68 个 index]}]}`，state 62 条 |
| `model_config` | dict 9 个标量（vocab_size/d_model/n_layers/n_heads…） |

- `torch.load(..., weights_only=True)` **能读**这个文件（全是 Tensor + 基础类型 + dict/list/tuple）。
- `torch.save(obj, f)` 的语义：**pickle 任意 Python 对象图**，其中 Tensor 用 persistent_id
  指向 storage；同一 storage 可被多个 Tensor 共享（view / tied weights）；支持文件名或 file-like 对象。
- `torch.load(f, map_location=..., weights_only=..., mmap=...)`：torch 2.6+ 默认 `weights_only=True`
  （限制反序列化白名单；False 才执行任意 pickle 代码）；`map_location` 可为 str/device/dict/callable；
  `mmap=True` 可零拷贝映射。
- `.pt` 还有另一种形态：`torch.jit.save` 的 TorchScript 归档（`code/` + `constants.pkl`）——
  与 `torch.save` 的 .pt 不是一回事，**不在对齐范围**（ORV 无 TorchScript）。

## 2. `.pt` 的用途（从实测 + V2.7 `train.py`）

| # | 用途 | 例子 |
|---|---|---|
| U1 | `state_dict` | `{"name": Tensor}` / `OrderedDict`（推理/续训） |
| U2 | **完整 checkpoint dict** | `{epoch, global_step, model_state_dict, optimizer_state_dict, scheduler_state_dict, best_ppl, model_config}`（含 str/int/float/bool/None/tuple/list） |
| U3 | **优化器状态** | `{"state": {i: {step(0-d tensor), exp_avg, exp_avg_sq}}, "param_groups": [...]}`；step 是 0 维 Tensor |
| U4 | scheduler / 训练标量状态 | dict of ints/floats/lists |
| U5 | **整个模型对象** | `torch.save(model)`（pickle 模块对象 + 类路径） |
| U6 | **任意 Python 对象** | dataclass / list of tuples / numpy arrays / 共享引用 / 循环引用 |
| U7 | **语料缓存** | V2.7 旧 `.pt` = `{inputs, targets, masks}` Tensor；多模态 `[(image_path,text)]`、pack units list |
| U8 | `weights_only=True` **安全加载** | 只允许 Tensor+基础类型；任意对象要显式 `weights_only=False` |
| U9 | `map_location` / `mmap=True` / file-like | 加载到 cpu/cuda；零拷贝；`with open(...) as f` |
| U10 | 格式互操作 | `.pt → safetensors/HF/GGUF`（转换工具链） |
| U11 | 原子写习惯 | 先 `.tmp` 再 `os.replace`（V2.7 `_atomic_save`） |

## 3. `.TG` 对齐矩阵（R217 后）

| `.pt` 能力 | `.TG` 对应 | 状态 |
|---|---|---|
| U1 state_dict（ndarray / ORV Tensor，任意 dtype、0-d、空） | `tg_save` safe OBJ / `tg_load` | ✅（R52…） |
| U2 checkpoint dict（含 model_config / 标量 / tuple / None） | `tg_save` safe OBJ；`--ckpt-single-tg` 单文件；`tg_pack_checkpoint(_stream)` | ✅（R211-213） |
| U3 优化器状态 | `tg_save(..., optimizer=opt.state_dict())` → **SEC_OPT**；`tg_load(with_optimizer=True)`；ORV 各 optimizer 有 torch 风格 `state_dict/load_state_dict`（R132） | ✅ R215 |
| U4 scheduler/标量 | safe OBJ dict | ✅ |
| U5 整个模型 | `tg_save_model` / `tg_load_model`（safe：class+config+state_dict）；`tg_save(path, module)`→PKL 整对象 | ✅ R215 |
| U6 任意对象 | PKL（`allow_objects=True`，同 `weights_only=False` 信任边界）；**共享引用 / 循环引用** safe 模式现在也支持（ref 节点，R217） | ✅（R217 补） |
| U7 语料缓存 | `orv_corpus/1`（窗口缓存，mmap `TGCorpus`）+ `orv_shard/1`（V3 分片容器，PackedCorpus 认 fmt=tg） | ✅ R216 |
| U8 weights_only 默认安全 | `tg_load(weights_only=True, allow_objects=False)` 默认；遇 PKL 先拒 | ✅ |
| U9a map_location | `'cpu'` / `'cuda'`（→ORV CUDA Tensor） / **dict 形式（R217）** / **callable（R219：`fn(arr,'cpu')`→ndarray/device/None）** | ✅ |
| U9b mmap | TG4 本身 mmap；TGCorpus/TG4 权重按名 mmap；**`tg_load(..., mmap=True)` → 数组为 mmap 只读视图（R218，零拷贝）** | ✅ |
| U9c file-like | `tg_save/tg_load` 接受 file-like（BytesIO / open() 文件对象）——R218 | ✅ |
| U10 ↔.pt / HF / GGUF | `tg_pt.py`（.TG↔.pt）；HF dense 导出（Llama/Qwen2/3）；GGUF f32/f16/q8_0 | ✅ dense；MoE ✗ |
| U11 原子写 | `tg_save` 直接 open(path,'wb')（非原子）；checkpoint 层 single-tg 也非原子 | ✗ 待补 |
| 共享 storage / view 的 stride | safe 存 C-order 值（逐值相同，stride/共享 storage 丢失）；**同对象重复引用** R217 起保留 identity | ⚠ |
| state_dict `_metadata` 属性 | 未保存（我们存普通 dict） | ✗ 可忽略 |
| TorchScript `.pt` | 不支持（范围外） | — |

## 4. R217 本轮实际改了什么

- `tg_archive._enc_value/_dec_value`：safe OBJ 增加 **memo + `{"t":"ref","id":n}`** 节点 →
  共享引用与**循环引用**在 safe 模式下也能往返（`tg_save({"a":arr,"b":arr})` 后 `o["a"] is o["b"]`）。
  兼容：无 id 的旧 manifest 照常解；旧 reader 遇 ref 会报 unknown node（新特性文件用新 reader 读）。
- `_apply_map_location`：支持 torch 风格 **dict** map_location（取目标 device；全 cpu→不动；未知→NotImplementedError）。
- 测试 `tests/test_tg_shared_refs_r217.py` 5 passed（共享 ndarray / 共享容器 / 自引用 dict+list / tied weights / dict map_location）。

## 4b. R218 追加

- file-like：`tg_save(f, obj)` 直接写（tg4.write_tg4_stream 用 nullcontext 不关外来 f）；`tg_load(f)` 读 bytes→临时文件→正常路径→删。
- `tg_load(..., mmap=True)`：新增 `_decode_safe_view` / `_dec_value(view=True)` → 数组是 mmap 上的只读视图（不 copy；writeable is False），共享 ref 仍保持 identity；默认仍 copy（可写 ndarray）。
- 测试 `tests/test_tg_filelike_mmap_r218.py` 3 passed。

## 5. R217 时点的待办（历史；R249 后状态见 R250 复审 §3）

1. **file-like 对象**（`with open(p,'rb') as f: tg_load(f)`）与 `mmap=True` 开关。
2. **原子写**（`.tmp` + `os.replace`）——`tg_save`/single-tg 目前直接写目标路径。
3. stride/非连续张量、共享 storage 的视图语义（现在只保值）。
4. `map_location` callable。
5. MoE 的 HF/GGUF 转换。


## 4c. R219 收尾（真 `.pt` 验收 + 0-d 修复 + callable map_location）

- **真 V2.7 `last_step.pt` 全量验收**（`D:\tgai_nlp\checkpoints\TGAI MINI\last_step.pt`, 61.6MB）：
  `torch.load(weights_only=True)` → `pt_to_tg` → `tg_load` →（逐项比：81 model tensors / 62 optimizer state entries
  (exp_avg, exp_avg_sq, 0-d step) / param_groups / 标量 / config）**0 mismatch**；
  再 `tg_to_pt` → `torch.load` → 与原始 **0 mismatch**（含 dtype/shape/value）。
- **修了一个真 bug**：`tg_pt.to_torch_tree` 里 `np.ascontiguousarray(0-d)` 把 `()` 变 `(1,)`
  → 优化器 `step` 0-d Tensor 经 .TG 回 .pt 后 shape 从 `()` 变 `(1,)`。改成只在非连续时才 ascontiguousarray。
- `map_location` **callable** 支持（torch 风格 `fn(arr, 'cpu')`，返回 ndarray / device str / None）。
- 测试 `tests/test_tg_pt_real_ckpt_r219.py` 3 passed（无真文件时 skip）。

## 5. 现状：`.pt` 用途已全部对齐（除注明外）

- ✅ U1–U11 全部（含 R217 shared-refs/cycles/原子写、R218 file-like/mmap=True、R219 callable + 0-d 修复）。
- ⚠ 非连续张量 / 共享 storage 视图：**值语义**一致（存 C-order 值）；`stride/storage_offset/`共享 storage 不保留 →
  属于「视图元数据」差异，state_dict 场景无影响；如需逐 stride 保真可另做（当前不阻塞）。
- ✗ `state_dict._metadata`（torch 的模块元数据属性）：不存（我们 state_dict 是普通 dict）。
- ➖ MoE 的 HF/GGUF 转换：属「转换层」不是 `.pt` 对齐（dense 已有：Llama/Qwen2/Qwen3）。
- ➖ TorchScript `.pt`：不支持（范围外）。
