# Track R 初稿：从零预训练与后训练全链路（R0–R3 作战计划）

> 📌 **文档索引**：本文件原名 `README-R0.md`，现位于 `track-r/docs/`，覆盖 R0–R3。后续任务见 [R4 任务规格](./R4-rlvr-grpo.md)；总览见 [track-r/README.md](../README.md)。

> 创建日期：2026-12-17（供 Neon 细化成可执行脚本与验证步骤）
> 参考蓝图：[@sermakarevich — How LLMs are trained](https://x.com/sermakarevich/status/2125651890838888581)（Level 0：~108M Qwen 风格小模型从随机权重走通全链路）

---

## 1. 目标与时间/额度分工

当前 Higgsfield Pro 余额 **610 credits**，预计 **12/20 或 12/21 到期重置**。把整条 Track R 拆成上下半场，确保本地免费调通再开机，不把远程额度浪费在 debug 上：

- **12/18（周五，本地 `binma-llm-pc` RTX 5060 Ti 16GB，0 credits）— 完成 R0**：
  环境搭建、模型参数核对、32K Tokenizer 训练、数据管道与分片、固定探针集、200 步本地冒烟 + checkpoint 续训验证、SFT/DPO 冒烟、GGUF 导出冒烟。
- **12/19–12/20（周六/日，烧本月 610 credits）— 完成 R1 + R2 + R3**：
  优先选高库存单卡 **RTX PRO 6000（96GB，98 credits/h，约 6.2h）** 或 **B200（176 credits/h，约 3.4h）**（开机前再核一次实时单价与库存，按秒计费，跑完即停）：
  - **R1 从零预训练**：1.5B–2B tokens FineWeb-Edu，记录 loss 与 perplexity 曲线（参考目标：从 ~32,000 降到 ~20–25）。
  - **R2 SFT**：50K 条 SmolTalk 对话，记录对话格式习得与事实知识变化。
  - **R3 DPO**：10K 条 UltraFeedback 偏好对，记录语气、长度与 reward accuracy。
  - 三个阶段 checkpoint 全部落盘保存并拉回本地（或留存 Higgsfield 持久化存储），转成 GGUF 在本机对照同一组探针 prompt。
- **12/21 重置后（下月新 610 credits）— R4 RLVR**：
  用 GSM8K 在自训 ~110M 模型 vs `Qwen3-0.6B` 上跑 GRPO 对照，验证“欠训练小模型 RL 无信号 vs 有底座模型涌现推理信号”。

---

## 2. 推荐工程方案（请 Neon 细化）

### 2.1 模型结构（~110M 参数，Qwen3 架构）
- 直接使用 HuggingFace `transformers` 的 `Qwen3Config` + `Qwen3ForCausalLM(config)` **随机初始化**（不从头手写自定义权重格式），原因：
  1. 原生兼容 `trl`（SFT / DPO / GRPO）；
  2. 原生兼容 `llama.cpp` 的 `convert_hf_to_gguf.py`，一键导出 GGUF 回本机测。
- 建议参数起点（请 Neon 写一个小脚本精确算出总参数量，调到 **105M–115M**）：
  - `vocab_size`: `32768`
  - `hidden_size`: `576` 或 `640`
  - `num_hidden_layers`: `12` 或 `16`
  - `num_attention_heads`: `9` 或 `10`（`head_dim = 64`）
  - `num_key_value_heads`: `3` 或 `2`（GQA）
  - `intermediate_size`: `1536` 或 `1792`（SwiGLU）
  - `max_position_embeddings`: `2048`（预训练序列长度 `seq_len = 1024` 或 `2048`）
  - `tie_word_embeddings`: `True`
- **请 Neon 确认**：本地安装的 `transformers` 版本是否支持 `Qwen3Config`（如不支持则检查升级或改用 `Qwen2Config`），且能通过 `~/llama.cpp/convert_hf_to_gguf.py` 导出 GGUF。

### 2.2 Tokenizer
- 基于 `HuggingFaceFW/fineweb-edu`（`sample-10BT`）流式采样约 **200,000** 篇文档，用 `tokenizers`（ByteLevel BPE）训练 **32,768** 词表。
- 预留好 chat special tokens：`<|endoftext|>`、`<|im_start|>`、`<|im_end|>`，并配置好 `tokenizer_config.json` 与标准 ChatML `chat_template`，确保 R2 SFT / R3 DPO 和 `llama-server --jinja` 无缝衔接。

### 2.3 数据管道
- **R1 预训练**：`HuggingFaceFW/fineweb-edu`（`sample-10BT`），流式下载并提前 tokenize + pack 成固定长度的 `.bin` / `.npy` 分片（目标总量 1.5B–2B tokens，另切出固定 5M–10M tokens 验证集；R0 冒烟先切 1–2 个小分片验证流程）。
- **R2 SFT**：`HuggingFaceTB/smoltalk` 采样 50K 对话，统一套用上述 `chat_template`，仅对 assistant 回复 token 计算 loss（mask 掉 system/user token）。
- **R3 DPO**：`HuggingFaceH4/ultrafeedback_binarized` 采样 10K 偏好对。

### 2.4 贯穿全链路的固定探针集（`probes.json`）
在 R0 写死 10–15 条固定 prompt，每次 R1 / R2 / R3 结束都自动跑一遍并落盘，方便横向看每个阶段到底改变了什么：
- 事实续写（如 `"The capital of France is"`、`"Water boils at"`）
- 身份与对话格式（如 `"Who are you?"`、`"Explain what a KV cache is in two sentences."`）
- 事实边界（如 `"What is the population of Tokyo?"`）
- 简单算术与逻辑（如 `"What is 17 * 24?"`）
- 简单安全/拒绝边界与语气对比（供 R3 DPO 对照长度与顺从度）

---

## 3. R0 明天在 `binma-llm-pc` 的具体交付物与验收清单（0 credits）

请 Neon 细化脚本目录结构（可直接在 `~/misc/track-r` 初始化 git repo，配合独立 `uv` / `venv` 虚拟环境）并逐项跑通验证：

1. [ ] **独立环境就绪**：`torch`（CUDA 可用，5060 Ti `sm_120` 正常）、`transformers`、`datasets`、`tokenizers`、`trl`、`accelerate` 均验证可导入且 GPU 可用。
2. [ ] **模型配置脚本（`model_config.py`）**：输出精确参数量（105M–115M），并验证随机初始化 forward/backward 正常。
3. [ ] **Tokenizer 训练脚本（`train_tokenizer.py`）**：在本地跑完 200K 文档 32K BPE，保存为标准 HF tokenizer 目录并验证 special tokens 与 `apply_chat_template`。
4. [ ] **预训练数据打包脚本（`prepare_pretrain_data.py`）**：支持流式拉取、断点续写、输出 token 计数与独立 val 分片；R0 先打出一个小分片（如 20M–50M tokens）+ val 分片验证。
5. [ ] **预训练脚本（`train_pretrain.py`）**：bf16、AdamW + cosine LR schedule + warmup、gradient accumulation、定期算 val loss / perplexity、保存 HF 格式 checkpoint、支持 `--resume` 断点续训、记录本地 JSONL/CSV 训练日志。
   - **R0 验收**：在 5060 Ti 上跑通 200 步冒烟，记录 tok/s、峰值显存、loss 下降，并验证中断后 `--resume` 无缝续训；估算在 RTX PRO 6000 / B200 上跑 1.5B–2B tokens 所需步数与时长。
6. [ ] **SFT 与 DPO 脚本（`train_sft.py`、`train_dpo.py`）**：基于 `trl`（或简洁 PyTorch）写好，在本地用冒烟 checkpoint 分别跑通 50–100 步确认无报错。
7. [ ] **探针评测与 GGUF 导出冒烟（`eval_probes.py`）**：对冒烟 checkpoint 跑一次 `probes.json`，并用 `~/llama.cpp/convert_hf_to_gguf.py` 验证能成功导出 GGUF 并被 `llama-cli` / `llama-server` 加载。
8. [ ] **远程开机清单**：整理一份 [`R0-R3-runbook-higgsfield.md`](./R0-R3-runbook-higgsfield.md)（原 `RUNBOOK-HIGGSFIELD.md`），写清开机后同步代码/数据、一键启动 R1→R2→R3、定期回传/持久化 checkpoint 以及跑完停机的命令。

---

## 4. 安全与纪律红线

- 拉取公开 HF 数据集只用本机已配置的只读 token；不使用 `trust_remote_code=True`。
- 不在远程服务上暴露公网端口（任何本地监控/TensorBoard 仅绑定 `127.0.0.1`）。
- Higgsfield 开机前先确认实时单价和剩余额度；远程只跑已验证无 bug 的完整训练，跑完确认 checkpoint 已持久化/回传后立刻停机。

---

## 5. 后续：R4（已拆分为独立任务文档）

原计划中的 “12/21 重置后 R4 RLVR” 已拆分为独立规格：[R4-rlvr-grpo.md](./R4-rlvr-grpo.md)（`Qwen3-0.6B` GSM8K GRPO 主跑 + 可选 108M 负向对照）。
