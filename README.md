# modern-llm-training

从零预训练一个 ~108M Qwen3 风格小模型，并走通现代 LLM 后训练全链路（预训练 → SFT → DPO → RLVR）的个人学习仓库。运行环境：本地 `binma-llm-pc`（RTX 5060 Ti 16GB，0 credits 调试）+ Higgsfield 云端单卡（RTX PRO 6000 96GB，按秒计费，跑完即停）。

> 参考蓝图：[@sermakarevich — How LLMs are trained](https://x.com/sermakarevich/status/2125651890838888581)

## 阶段总览

| 阶段 | 内容 | 状态 | 文档 |
| :--- | :--- | :--- | :--- |
| **R0** | 本地端到端冒烟：环境、Tokenizer、数据分片、200 步预训练 + 续训、SFT/DPO 冒烟、GGUF 导出 | ✅ 已完成（2026-12-18） | [R0–R3 作战计划](./track-r/docs/R0-R3-plan.md) |
| **R1** | 云端预训练：2.0B tokens FineWeb-Edu，`val_loss=3.2416` / **`val_ppl=25.57`** | ✅ 已完成（2026-12-19/20） | [云端 Runbook](./track-r/docs/R0-R3-runbook-higgsfield.md) |
| **R2** | SFT：50K SmolTalk（assistant-only loss） | ✅ 已完成（2026-12-20） | [执行账本](./track-r/docs/R0-R3-ledger.md) |
| **R3** | DPO：10K UltraFeedback（`beta=0.1`） | ✅ 已完成（2026-12-20） | [执行账本](./track-r/docs/R0-R3-ledger.md) |
| **R4** | **RLVR / GRPO on GSM8K**：`Qwen3-0.6B` 正向主跑 + 可选 108M（R2/R3）负向对照 | 🆕 新任务，待启动 | [**R4 任务规格**](./track-r/docs/R4-rlvr-grpo.md) |
| **R5**（按需） | 拉回 `/workspace/track-r-checkpoints.tar.gz`，导出 F16 GGUF，本机 `llama.cpp` 并排探针对照 | ⏳ 按需 | [R4 文档 `9](./track-r/docs/R4-rlvr-grpo.md#9-r5按需拉回-checkpoint-并本机-gguf-对照) |

模型：`Qwen3ForCausalLM` 107.76M（`configs/model_108m.json`：768×12，GQA 12/4，`head_dim=64`，SwiGLU 2304，`vocab_size=32768`，`tie_word_embeddings=True`）。

## 仓库结构

```text
modern-llm-training/
├── README.md                  # 本文件：阶段总览
└── track-r/                   # Track R：从零训练全链路
    ├── README.md              # Track R 索引：目录、环境、红线
    ├── docs/                  # 所有文档（R0–R3 已完成 + R4 新任务）
    ├── scripts/               # 训练/评测/导出脚本（R0–R3 已验证，勿随意改动）
    ├── configs/               # 模型配置
    ├── tokenizer/             # 32K ByteLevel BPE + ChatML 模板
    └── probes.json            # 固定 12 条探针 prompt
```

脚本、配置、数据路径均未变动；云端 Runbook 里的 `cd .../track-r` 与 `scripts/*.py` 命令仍然有效。
