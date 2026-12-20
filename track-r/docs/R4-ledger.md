# Track R · R4（GSM8K GRPO / RLVR）实验台账

> 规格文档：[R4-rlvr-grpo.md](./R4-rlvr-grpo.md) ｜ 前置台账：[R0-R3-ledger.md](./R0-R3-ledger.md) ｜ 索引：[`track-r/README.md`](../README.md)
> 最后更新：2026-12-20

---

## 1. 运行与花费总表

| 阶段 | 日期 | 环境 / GPU | 模型 | 配置摘要 | 耗时 | 花费 (credits) | 状态 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **R4-0 基线** | 2026-12-20 | 本地 `binma-llm-pc`（RTX 5060 Ti 16GB） | `Qwen3-0.6B` | `gsm8k_eval100.json`（seed 3407），greedy `k=1` + sampled `k=8`（T=0.7, top_p=0.95, max_new=512） | 33.5s + 224.0s | 0 | ✅ 完成 |
| **R4-0 冒烟** | 2026-12-20 | 本地 `binma-llm-pc`（RTX 5060 Ti 16GB） | `Qwen3-0.6B`（全参 bf16） | `G=4, bs=4, grad_accum=4, max_len=512, lr=5e-6, beta=0.04`；0→20 步 + `--resume auto` 20→30 步 | 续训 10 步 78.7s（纯步 ~5–7 s/step） | 0 | ✅ 完成 |
| **R4-1 主跑** | 待执行 | Higgsfield AI（1× RTX PRO 6000 96GB @ 98 credits/h） | `Qwen3-0.6B`（全参 bf16） | 预计 `G=8, bs=32, grad_accum=2, 400 steps` + 全量 1,319 题前后评测 | 预计 ~1.0–1.2h | 预计 ~100–120 | ⏳ 待开机 |

---

## 2. 底座核验（`~/misc/models/Qwen3-0.6B`）

- **格式与架构**：HF `safetensors`（1.5 GB），`Qwen3ForCausalLM`，**596.05M** 参数，`max_position_embeddings = 40960`，`pad_token_id = 151643`，`eos_token_id = 151645`。
- **模板与模式**：带 `chat_template` 的混合思考模型（instruct 混合版）；`enable_thinking=False` 渲染出 `<|im_start|>assistant\n<think>\n\n</think>\n\n`，R4 评测与训练统一锁定非思考模式。
- **软件栈（本机 `.venv`）**：Python 3.12.3，`torch 2.11.0+cu128`，`transformers 5.27.1`，`trl 1.20.0`，`datasets 5.2.0`。

---

## 3. R4-0 基线评测（100 题固定切片 `data/gsm8k_eval100.json`）

输出文件（本地未入库）：`runs/r4_baseline/eval_qwen3_0p6b_slice100.json`

| 模式 | `pass@1` | `pass@8` | `diag_last_num` | `format_rate` | `mean_tokens` | `clipped_rate` | `acc_zero_std_frac` | `all_zero` / `all_one` | 耗时 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Greedy (`k=1, T=0.0`)** | **0.64** | — | 0.69 | 0.74 | 239.18 | 0.03 | 1.00 | 0.36 / 0.64 | 33.49s |
| **Sampled (`k=8, T=0.7`)** | **0.63** | **0.86** | 0.67 | 0.7288 | 242.63 | 0.0338 | **0.41** | 0.14 / 0.27 | 224.04s |

**关键读数**：
- `pass@8 = 0.86` 比 greedy `pass@1 = 0.64` 高出 **+22pp**，说明 `Qwen3-0.6B` 底座已具备大量正确推理路径，RLVR 放大空间充足；其中 `diag_last_num = 0.69` 表明仅靠 `\boxed{}` 格式对齐即可先回收 ~5pp。
- `acc_zero_std_frac = 0.41`（59% 的题目组内有对有错），处于 GRPO 梯度信号最健康的区间。
- 平均输出 ~242 tokens、`clipped_rate` 仅 ~3.4%，训练锁定 `max_completion_length = 512` 即可。

---

## 4. R4-0 本地 GRPO 冒烟验收（`runs/r4_smoke_qwen3`）

- **全参显存实测**：峰值 **`8,852.2 MiB`（~8.6 GiB / 16 GiB）**，无需退回 LoRA。
- **断点续训验证**：`checkpoint-20` → `--resume auto` 续训至 `step 30`，正常落盘 `traces_step_00020.json`（9.6K）、`traces_step_00030.json`（9.3K）与 `final/`（1.2G）。
- **末尾 3 步关键指标（`metrics.jsonl`）**：

| Step | `accuracy_reward` | `format_reward` | `frac_reward_zero_std`（TRL 总奖励） | `acc_zero_std_frac`（仅准确率） | `kl` | `grad_norm` | `entropy` | `mean_len` | `step_time` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 28 | 0.9375 | 0.0875 | 0.50 | 0.75（all_one 0.75） | 0.0075 | 2.77 | 0.159 | 186.4 | 4.54s |
| 29 | 0.8125 | 0.0813 | **0.25** | **0.75**（all_one 0.75） | 0.0063 | 3.17 | 0.153 | 235.3 | 6.33s |
| 30 | 0.6875 | 0.0688 | 0.25 | 0.50（all_one 0.50） | 0.0066 | 3.06 | 0.177 | 248.3 | 8.88s |

> 注：Step 29 实证了分拆指标的必要性——TRL 内置 `frac_reward_zero_std = 0.25`，但仅看准确率时 `acc_zero_std_frac = 0.75`，格式奖励的微小差异确实会掩盖真实准确率零方差比例。

---

## 5. 本阶段踩坑与已固化修复（`scripts/train_grpo.py`）

1. **`ref_model` 绕过 `use_kernels=False`**：`beta > 0` 时 `GRPOTrainer` 会在内部再次调用 `from_pretrained()` 加载冻结 `ref_model`，触发 `transformers 5.27.1` 自动注入 Hub `LigerRMSNorm` Triton kernel（无 `Python.h` 报错）。已通过为 `PreTrainedModel.from_pretrained` 设置默认 `use_kernels=False` 兜底。
2. **`trl 1.20.0` `fused_lm_head` 无条件走 Triton**：`trl/kernels/chunked_logprob.py` 默认走 Triton `_forward_kernel`。已在 `train_grpo.py` 中自动检测 `Python.h`：本机缺失时自动将 `_TRITON_AVAILABLE = False` 切回 TRL 内置纯 PyTorch 分块实现；云端装好 `python3.12-dev` 后自动启用 Triton 加速。
