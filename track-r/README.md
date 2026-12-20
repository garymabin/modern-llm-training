# Track R：从零预训练与后训练全链路

Track R 把 ~108M Qwen3 小模型从随机权重一路训到 SFT/DPO，再用真实底座 `Qwen3-0.6B` 验证 RLVR（GRPO）。总览见 [../README.md](../README.md)。

## 文档索引（`docs/`）

| 文档 | 用途 | 阶段 |
| :--- | :--- | :--- |
| [R0-R3-plan.md](./docs/R0-R3-plan.md) | 初稿作战计划（原 `README-R0.md`）：目标、额度分工、模型/Tokenizer/数据方案、R0 任务清单、红线 | R0–R3 |
| [R0-R3-runbook-higgsfield.md](./docs/R0-R3-runbook-higgsfield.md) | Higgsfield 云端 Runbook（原 `RUNBOOK-HIGGSFIELD.md`）：开机 bootstrap、R1→R3 命令、探针、停机、基准 | R1–R3（R4 沿用其 bootstrap） |
| [R0-R3-ledger.md](./docs/R0-R3-ledger.md) | 执行账本（原 `LEDGER.md`）：credits 台账、各阶段结果、探针结论、产物位置 | R0–R3 |
| [**R4-rlvr-grpo.md**](./docs/R4-rlvr-grpo.md) | **新任务**：GSM8K GRPO/RLVR 任务规格（本地冒烟 + 云端预算 + 验收） | **R4** |

## 目录

```text
track-r/
├── docs/        # 文档（见上表）
├── scripts/     # eval_probes / export_gguf / model_config / prepare_pretrain_data / train_{tokenizer,pretrain,sft,dpo}.py
├── configs/     # model_108m.json
├── tokenizer/   # chat_template.jinja / tokenizer.json / tokenizer_config.json
├── probes.json
├── data/        # （未入库）分片数据
└── runs/        # （未入库）各阶段 checkpoint / 日志
```

R4 新脚本放在 `scripts/` 下用新文件名（建议 `eval_gsm8k.py`、`gsm8k_reward.py`、`train_grpo.py`），**不覆盖** R0–R3 已验证脚本；产物放 `runs/r4_*`。

## 共享环境与红线

- 本机共享 `.venv`（Python 3.12.3，`torch 2.11.0+cu128`，`transformers 5.27.1`，`trl 1.20.0`，`datasets 5.2.0`）。
- 不使用 `trust_remote_code=True`；监控/服务只绑定 `127.0.0.1`；不打印 `HF_TOKEN`/SSH key。
- Higgsfield 开机前核实时单价与余额，跑完确认产物已持久化后立刻停机。
