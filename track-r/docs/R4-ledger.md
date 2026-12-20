# Track R · R4（GSM8K GRPO / RLVR）实验台账

> 规格文档：[R4-rlvr-grpo.md](./R4-rlvr-grpo.md) ｜ 前置台账：[R0-R3-ledger.md](./R0-R3-ledger.md) ｜ 索引：[`track-r/README.md`](../README.md)
> 最后更新：2026-12-20 ｜ 状态：**✅ R4-0 与 R4-1（正负对照）全部完成并验收**

---

## 1. 运行与花费总表

| 阶段 | 日期 | 环境 / GPU | 模型 | 配置摘要 | 耗时 | 花费 (credits) | 状态 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **R4-0 基线** | 2026-12-20 | 本地 `binma-llm-pc`（RTX 5060 Ti 16GB） | `Qwen3-0.6B` | `gsm8k_eval100.json`（seed 3407），greedy `k=1` + sampled `k=8`（T=0.7, top_p=0.95, max_new=512） | 33.5s + 224.0s | 0 | ✅ 完成 |
| **R4-0 冒烟** | 2026-12-20 | 本地 `binma-llm-pc`（RTX 5060 Ti 16GB） | `Qwen3-0.6B`（全参 bf16） | `G=4, bs=4, grad_accum=4, max_len=512, lr=5e-6, beta=0.04`；0→20 步 + `--resume auto` 20→30 步 | 续训 10 步 78.7s（纯步 ~5–7 s/step） | 0 | ✅ 完成 |
| **R4-1 主跑 + 负向对照** | 2026-12-20 | Higgsfield AI（1× RTX PRO 6000 96GB @ 98 credits/h） | `Qwen3-0.6B`（400 步）+ `108M R3`（16 步对照） | 全量 1,319 题前后评测 + 0.6B 全参 GRPO（`G=8, bs=16, grad_accum=4`）+ 108M `slice100` 基线与 16 步 GRPO 对照 | **1h 19m 08s** | **129.25**（停机后余额 **130.89**） | ✅ 完成并停机 |

---

## 2. 底座与环境核验

- **正向底座 `Qwen3-0.6B`**：HF `safetensors`（1.5 GB），`Qwen3ForCausalLM`，**596.05M** 参数，`max_position_embeddings = 40960`，`pad_token_id = 151643`，`eos_token_id = 151645`。带 `chat_template` 的混合思考模型；R4 全程锁定 `enable_thinking=False`（渲染出 `<|im_start|>assistant\n<think>\n\n</think>\n\n`）。
- **负向底座 `108M R3 DPO`**：`/workspace/modern-llm-training/track-r/runs/r3_dpo/final`（107.76M，ChatML 模板，`max_position_embeddings = 2048`）。
- **软件栈对齐**：
  - 本地 `binma-llm-pc`：Python 3.12.3，`torch 2.11.0+cu128`，`transformers 5.27.1`，`trl 1.20.0`，`datasets 5.2.0`。
  - 云端 RTX PRO 6000：Python 3.12.3，`torch 2.13.0+cu130`，`transformers 5.27.1`，`trl 1.20.0`，`datasets 5.2.0`（安装 `gcc` + `python3.12-dev` 开启 Triton）。

---

## 3. R4-0 本地基线与冒烟（0 credits）

### 3.1 100 题固定切片基线（`data/gsm8k_eval100.json`，seed 3407）

| 模式 | `pass@1` | `pass@8` | `diag_last_num` | `format_rate` | `mean_tokens` | `clipped_rate` | `acc_zero_std_frac` | `all_zero / all_one` | 耗时 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Greedy (`k=1, T=0.0`)** | **0.64** | — | 0.69 | 0.74 | 239.18 | 0.03 | 1.00 | 0.36 / 0.64 | 33.49s |
| **Sampled (`k=8, T=0.7`)** | **0.63** | **0.86** | 0.67 | 0.7288 | 242.63 | 0.0338 | **0.41** | 0.14 / 0.27 | 224.04s |

### 3.2 本地 30 步全参 GRPO 冒烟（`runs/r4_smoke_qwen3`）
- 峰值显存 **`8,852.2 MiB`**（~8.6 GiB / 16 GiB），无需退 LoRA；`checkpoint-20` → `--resume auto` 续训至 `step 30` 验证通过。
- Step 29 实证分拆监控必要性：TRL `frac_reward_zero_std = 0.25`，仅准确率 `acc_zero_std_frac = 0.75`。

---

## 4. R4-1 云端正向主跑（`Qwen3-0.6B`，400 步全参 GRPO）

### 4.1 全量 GSM8K `test`（1,319 题，greedy，非思考模式）Before vs. After

| 指标 | Before（原生 `Qwen3-0.6B`） | After（GRPO 400 步） | 变化 |
| :--- | :--- | :--- | :--- |
| **Strict `pass@1`（`\boxed{}`/`####`）** | **`59.59%`**（786 / 1,319） | **`67.02%`**（884 / 1,319） | **`+7.43pp`（+98 题，超过 ≥+5pp 目标）** |
| **纯推理 `diag_last_num_pass@1`** | `62.02%` | **`67.78%`** | **`+5.76pp`（真推理放大，不止格式对齐）** |
| **格式合规率 `format_rate`** | `76.42%` | **`95.38%`** | `+18.96pp` |
| **平均输出长度 `mean_tokens`** | `243.05` | `255.96` | `+12.9`（无长度爆炸） |
| **截断率 `clipped_rate`** | `2.05%` | `2.96%` | `+0.91pp` |
| **评测耗时** | 108.78s（bs=128） | 130.04s（bs=64） | — |

### 4.2 400 步训练曲线（50 步滚动均值，`runs/r4_grpo_qwen3_0p6b/metrics.jsonl`）

训练总耗时 `3,155.31s`（52.6 min），均值 `7.89 s/step`，峰值显存 `10,400.6 MiB`（占 96 GB 约 10.6%）。

| 步数区间 | `accuracy_reward` | `format_reward` | `acc_zero_std` | `all_zero / all_one` | `kl` | `entropy` | `mean_len` | `clip%` | `s/step` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1–50** | `0.6194` | `0.0864` | `0.4500` | `0.12 / 0.33` | `0.0032` | `0.1793` | `249.6` | `2.97%` | `7.98s` |
| **51–100** | `0.7113` | `0.0948` | `0.5175` | `0.09 / 0.43` | `0.0077` | `0.1742` | `251.6` | `2.25%` | `7.88s` |
| **101–150** | `0.6891` | `0.0948` | `0.4975` | `0.10 / 0.40` | `0.0068` | `0.1786` | `242.6` | `3.72%` | `7.62s` |
| **151–200** | `0.6834` | `0.0966` | `0.4975` | `0.10 / 0.40` | `0.0068` | `0.1745` | `239.3` | `1.75%` | `7.46s` |
| **201–250** | `0.6931` | `0.0972` | `0.4925` | `0.10 / 0.39` | `0.0069` | `0.1714` | `247.1` | `1.81%` | `7.56s` |
| **251–300** | `0.6950` | `0.0948` | `0.5050` | `0.08 / 0.42` | `0.0069` | `0.1729` | `250.3` | `3.56%` | `7.80s` |
| **301–350** | `0.7056` | `0.0952` | `0.5100` | `0.09 / 0.42` | `0.0067` | `0.1742` | `244.1` | `3.00%` | `7.44s` |
| **351–400** | `0.6853` | `0.0935` | `0.5125` | `0.10 / 0.41` | `0.0066` | `0.1730` | `248.9` | `3.94%` | `7.58s` |

- **8 题固定 Trace（greedy）**：`step 100: 4/8 (50.0%)` → `step 200: 6/8 (75.0%)` → `step 300: 6/8 (75.0%)` → `step 400: 5/8 (62.5%)`（`fmt = 0.087`）。

---

## 5. R4-1 云端负向对照（`108M R3 DPO`，奖励方差崩塌实证）

### 5.1 `slice100` 基线（`runs/r4_ctrl_108m/eval_r3_108m_before_slice100.json`）
- **Greedy (`k=1`)**：`pass@1 = 0.0%`，`diag_last_num = 1.0%`，`format_rate = 0.0%`，`mean_tokens = 512.0`（`clipped_rate = 100%`），耗时 32.0s。
- **Sampled (`k=8, T=0.7`)**：`pass@1 = 0.0%`，`pass@8 = 3.0%`，`format_rate = 6.88%`，`mean_tokens = 512.0`（`clipped_rate = 100%`），**`acc_zero_std_frac = 0.97`**（`all_zero = 0.97`, `all_one = 0.00`），耗时 320.2s。

### 5.2 GRPO 16 步（1,024 条 rollout，提前截停省下 ~45 credits）
- `accuracy_reward = 0.0010`（1,024 条仅 Step 5 蒙对 1 条），`format_reward = 0.0047`，`clipped_ratio = 100%`，`step_time = 19.92s`。
- **`acc_zero_std_frac = 0.9922`**（`all_zero = 0.9922`, `all_one = 0.00`），全程 **`loss = 0.0`、`grad_norm = 0.0`、`kl = 0.0`**。
- **指标陷阱实证**：TRL 内置 `frac_reward_zero_std = 0.6953`（被零星 `format_reward` 掩盖成看似有 30% 方差），而分拆的 `acc_zero_std_frac = 0.9922` 准确捕获了真实准确率零方差崩塌。

### 5.3 核心假设结论
- **正向（`Qwen3-0.6B`）**：底座已有数学推理影子（`pass@8 = 86%`、`acc_zero_std = 0.41`）→ GRPO 提供稳定梯度 → 全量 GSM8K `pass@1` 从 `59.59%` 跃升至 `67.02%`（`+7.43pp`，纯推理 `+5.76pp`）。
- **负向（`108M R3`）**：底座几乎无解题能力（`pass@8 = 3%`、`clipped = 100%`）→ `acc_zero_std = 0.992` → 优势与梯度归零 → **实证“RL 不能凭空造能力，只放大底座已有分布”**。

---

## 6. 持久化产物与工程踩坑记录

- **云端 `/workspace` 持久化目录**（`/workspace/modern-llm-training/track-r/runs/`）：
  - `r4_baseline/eval_qwen3_0p6b_full1319.json`
  - `r4_grpo_qwen3_0p6b/`（含 `final/` 1.2 GB 完整权重、`eval_after_full1319.json`、`metrics.jsonl`、`run_summary.json`、`traces_step_00100..00400.json`）
  - `r4_ctrl_108m/`（含 `eval_r3_108m_before_slice100.json`、`metrics.jsonl`）
- **已固化修复（`scripts/train_grpo.py`）**：
  1. `PreTrainedModel.from_pretrained` 默认注入 `use_kernels=False`，防止 `GRPOTrainer` 内部加载冻结 `ref_model` 时触发 Hub `LigerRMSNorm` JIT。
  2. 自动检测 `Python.h`：无头文件环境自动将 `trl.kernels.chunked_logprob._TRITON_AVAILABLE = False` 切回纯 PyTorch 分块 logprob；云端安装 `python3.12-dev` 后自动启用 Triton。
