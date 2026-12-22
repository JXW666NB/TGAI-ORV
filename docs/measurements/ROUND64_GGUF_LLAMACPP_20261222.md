# R64 V100 — TG4→GGUF 写出：真实 llama.cpp 加载/生成验证

> 目标：验证 `tg_export_gguf` 写出的 GGUF v3 不只是自家 GGUFReader 能读，而是被 llama.cpp 真正加载。
> 环境：V100-PCIE-32GB（空闲），`D:\llama-cpp-cuda\llama-cli.exe` / `llama-tokenize.exe`；ORV `D:\orv_r58\python`。

## 模型

dense llama 小模型：D=32, L=2, NH=4, KV=2, head_dim=8, FF=64, vocab=64, max_seq=128；
随机权重（仅验证加载/结构化，不评价生成质量）；ASCII 词表 `<pad>,<unk>,<bos>,<eos>` + 60 个字母数字；
21 个 tensor，F32，GGUF bytes=93792（补 pre 字段后）。

## 结果

1. `llama-tokenize.exe -m tiny_llama_ascii.gguf -p abc` → **RC=0**：
   - token ids：`a→4`, `b→5`, `c→6`，与 TG4 词表顺序一致；
   - 初次无 `tokenizer.ggml.pre` 时有 warning “missing pre-tokenizer type, using 'default'”；
     写入 `tokenizer.ggml.pre = "default"`（qwen2/qwen3 → "qwen2"）后该 warning 消失。
2. `llama-cli.exe -m tiny_llama_ascii.gguf -p abc -n 4 -c 32 -t 2 --no-warmup --no-conversation --single-turn`
   （stdin=DEVNULL）→ 成功退出并生成 4 token（随机权重输出如 `L4Qj` / `gslf`），
   日志采样 `Prompt: 1011.6 t/s | Generation: 2392.3 t/s`。
   - 注：第一次用 `-no-cnv --simple-io` 时进入交互 prompt 循环（非 GGUF 错误）；改成
     `--no-conversation --single-turn` 后正常单轮退出。

## 仍存在的 llama.cpp 警告（如实记录）

- `model vocab missing newline token, using special_pad_id instead`：构建的 ASCII 测试词表不含换行 token，
  不是 writer 的格式错误；真实 Qwen/llama 词表含换行 token。
- `llama-tokenize` 里出现 `llama_context: n_ctx_seq (512) > n_ctx_train (0)`：llama-tokenize 的
  context 视图下 n_ctx_train 报 0；自家 GGUFReader 正确读到 `context_length=128`。尚未定位/未修复。
- Qwen2/Qwen3 的 `tokenizer.ggml.pre="qwen2"` 与 merges 尚未在 llama.cpp 实测；本轮只验证 llama arch、
  空 merges 的 ASCII 词表。
- 仅 F32；无 F16/量化。

## R65 追加：Qwen2（QKV bias）与 Qwen3（q_norm/k_norm）tiny GGUF 实加载

用同尺寸 tiny Qwen2/Qwen3 权重（V=64,D=32,L=2,NH=4,KV=2,head_dim=8,FF=64；ASCII 64 tokens）：

| arch | tensors | llama-tokenize | llama-cli (`--no-conversation --single-turn -n 4`) |
|---|---:|---|---|
| qwen2（含 attn_q/k/v.bias） | 27 | RC=0，a/b/c→4/5/6 | 成功加载、生成 4 token、Exiting；无 error |
| qwen3（含 attn_q_norm/attn_k_norm） | 25 | RC=0，a/b/c→4/5/6 | 成功加载、生成 4 token、Exiting；无 error |

- 元数据 `general.architecture` 分别 qwen2/qwen3，`tokenizer.ggml.pre="qwen2"`；`GGUFReader` 单测已加 Qwen2 bias 路径
  （`tests/test_tg_gguf_export.py` 3 passed）。
- 实测仍有 1 条 `W load` 警告（同为测试词表缺 newline token）；未用真实 Qwen 词表/merges。
- V100 上仍在 `D:\orv_r58` 测试包，未改 V100 已安装的旧 tgai_go。

## R66 追加：F16 混合精度 GGUF（norm/bias 保 F32）

- `tg_export_gguf(..., dtype="f16")`：**norm 权重 + 所有 `.bias` 保持 F32，其余 tensor F16**
  （`general.file_type=1`；tensor 按各自 ggml type 0/1 写）。
- 第一次「全部转 F16」的版本：`llama-tokenize` RC=0，但 `llama-cli` CUDA 崩在
  `ggml-cuda/binbcast.cu:293 GGML_ASSERT(nb10 % sizeof(src1_t) == 0)`；改为上述混合精度后：
  - `llama-tokenize` **RC=0**；
  - `llama-cli ... -p abc -n 4 --no-conversation --single-turn` **RC=0、Exiting、无 error/assert**，
    生成 4 token（random weights），`Prompt ~972 t/s | Generation ~2224 t/s`。
- GGUF bytes：F32 93,792 → F16 混合 48,736（约 0.52×）；`tests/test_tg_gguf_export.py` **4 passed**
  （混合类型 roundtrip：norm/bias 按 F32、其余按 F16 与 load_tg 值逐元素相等）。
- 仍只验证 tiny llama arch；Qwen2/3 的 F16 未实加载；无量化。

## R80 追加：Q8_0 量化 GGUF（norm/bias 保 F32）V100 实加载

- `tg_export_gguf(..., dtype="q8_0")`：norm 权重与所有 `.bias` 保持 F32；其余 2D 权重按 GGML Q8_0
  块量化（每 32 元素：f16 scale `d=max|x|/127` + 32 int8 → 34 bytes/块）；`general.file_type=7`。
  不满足 32 整除/非 2D 的 tensor 留在 F32（本 fixture 全部 2D 权重可量化）。
- tiny llama ASCII GGUF：F32 **93,792** → F16 混合 **48,736** → **Q8_0 27,616 bytes**（约 0.294× F32）。
- **V100**：`llama-tokenize` **RC=0**；`llama-cli ... -p abc -n 4 --no-conversation --single-turn`
  **RC=0、Exiting、无 error/assert**，生成 4 token（`Prompt ~611.6 t/s | Generation ~2158.3 t/s`）。
- `tests/test_tg_gguf_export.py` **5 passed**：新增 Q8_0 roundtrip（type 8/F32 norm-bias/分块反量化误差
  ≤ amax/127、相对 Frobenius <1%）；F32/F16 路径无变化。
- 边界：仅 tiny llama；Qwen2/3 Q8_0 未实加载；未做 Q4 等其它量化；Q8_0 的 scale/取整实现按
  llama.cpp block 布局手写，已通过 llama.cpp 实加载。

## R81 追加：Qwen2/Qwen3 的 F16 与 Q8_0 GGUF V100 实加载

| arch | dtype | bytes | llama-tokenize | llama-cli (`-p abc -n 4 --no-conversation --single-turn`) |
|---|---|---:|---|---|
| qwen2 (QKV bias) | f16 | 49,536 | RC=0 | RC=0、Exiting、无 error/assert |
| qwen2 | q8_0 | 28,416 | RC=0 | RC=0、Exiting、无 error/assert |
| qwen3 (q/k norm) | f16 | 49,152 | RC=0 | RC=0、Exiting、无 error/assert |
| qwen3 | q8_0 | 28,032 | RC=0 | RC=0、Exiting、无 error/assert |

Qwen2/Qwen3 先前只验证 F32；本轮补齐 F16 混合（norm/bias F32）与 Q8_0（norm/bias 可按 F32；
qwen2 bias 全部保留 F32）。仍只验证 tiny 随机权重 + ASCII 64 token 词表（无 merges），
未做 Q4 等其它量化、未测真实 Qwen 词表。
