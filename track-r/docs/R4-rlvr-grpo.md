# Track R · R4：GSM8K GRPO / RLVR 任务规格

> 创建日期：2026-12-20 ｜ 状态：**规格已写好，待 Neon 细化并实现脚本**
> 前置：R0–R3 已完成（见 [R0-R3-ledger.md](./R0-R3-ledger.md)）；云端开机流程沿用 [R0-R3-runbook-higgsfield.md](./R0-R3-runbook-higgsfield.md) 的 bootstrap 与 nohup 约定。
> 索引：[`track-r/README.md`](../README.md) ｜ [总览](../../README.md)

---

## 1. 目标与核心假设

**目标**：用 GSM8K 数学题的可验证奖励（RLVR），跑 GRPO 后训练，亲眼看到“RL 放大底座已有能力”。

**核心假设**：GRPO 的优势值 `A_i = (r_i - mean(r)) / std(r)` 依赖**组内奖励方差**。

- **正向主跑（Primary）**：已有真实底座 **`Qwen3-0.6B`**（本机已下载：`~/misc/models/Qwen3-0.6B`）。预训练里见过大量数学，零样本能答对一部分题 → 组内有对有错 → 有有效梯度 → GSM8K 准确率应上升，并可能涌现更完整的分步推理/自我检查。
- **负向对照（Optional）**：R2/R3 的 **107.76M** 自训模型（`runs/r2_sft/final` 与 `runs/r3_dpo/final`）。R3 探针已显示它连 `17 * 24` 都算不对 → 多数题 0/G 全错 → 组内方差为 0 → 优势为 0 → **没有学习信号**（reward-variance collapse）。
- 两者对照的目的：验证“RL 不能凭空造能力，只放大底座里已有的影子”。若不想再烧卡，可只跑 `Qwen3-0.6B`；负向对照优先在本地 5060 Ti 免费跑完 R4-0 的版本，云端只在额度有余时补跑短版。

> 注意：若奖励里混入格式奖励，**总奖励**的方差可能在“全错但格式有差异”时非零，掩盖 108M 的信号崩塌。因此必须**分别**记录准确率奖励与格式奖励，并单独统计**仅准确率**的零方差比例（见 `3.4）。

---

## 2. 环境与 R0 遗留注意事项

- 共享 `.venv`：Python 3.12.3，`torch 2.11.0+cu128`，`transformers 5.27.1`，`trl 1.20.0`（已确认可导入 `GRPOTrainer` / `GRPOConfig`），`datasets 5.2.0`。Blackwell `sm_120` bf16 已验证。
- `from_pretrained()` 一律传 `use_kernels=False`（transformers 5.27.1 会自动注入 Hub Liger/Triton kernel，无 `python3.12-dev` 会失败）。
- 使用 streaming datasets 的脚本，在 flush 后用 `os._exit(0)` 退出，规避 Python 3.12 `PyGILState_Release` 退出崩溃（让 `&&` 链返回 0）。GSM8K 体量很小（7,473 train / 1,319 test），直接非 streaming 加载即可，一般不会触发。
- 任何监控/TensorBoard/推理服务（含 `llama-server`、vLLM server）**只绑 `127.0.0.1`**；不用 `trust_remote_code=True`。
- 云端：`.venv` 不放 `/workspace`，装在本地 SSD（`/opt/venv`）；云端预装 torch 版本与本机不同（见 Runbook `0），**GRPO 的 `trl` 版本需与本机 1.20.0 对齐或在本机复验**。
- `Qwen3-0.6B` 是混合思考模型：评测与训练统一用 `chat_template` 的 `enable_thinking=False`（非思考模式），避免长 <think> 拖垮生成与显存；是否开启思考作为后续扩展，不在 R4 范围。
- 开工前请 Neon 先确认 `~/misc/models/Qwen3-0.6B` 是 instruct 混合版还是 Base，并在本文件登记（影响 prompt 模板与基线准确率）。

---

## 3. 数据集与可验证奖励设计

### 3.1 数据集
- `openai/gsm8k`，配置 `main`：`train` 7,473 题用于 RL，`test` 1,319 题仅用于最终 before/after 评测。
- 固定评测切片：从 `test` 按固定种子（建议 `3407`）抽 **100 题**，索引存 `data/gsm8k_eval100.json`，所有基线/中途/最终评测共用同一切片，保证可比。
- 金标答案：数据集 `answer` 字段里 `####` 之后的数字。

### 3.2 Prompt
- 系统/用户提示要求“一步步推理，并把最终答案放在 `\boxed{}` 里”。两个模型使用各自 tokenizer 的 chat template（Qwen3-0.6B 官方模板；108M 用 `track-r/tokenizer/chat_template.jinja` 的 ChatML）。
- 注意 108M 的 `max_position_embeddings=2048`，prompt + completion 需控制在 2048 内。

### 3.3 答案抽取与归一化（严格）
抽取优先级：
1. 最后一个 `\boxed{...}`；
2. 行首/行内 `#### <num>`；
3. （仅用于**诊断日志**，不给奖励）文本中最后一个数字。

归一化：去千分位逗号、`$`、`%`、单位与首尾空白；`12.0` → `12`；分数/小数用 `fractions.Fraction` / `Decimal` 比较；失败视为不匹配。

### 3.4 奖励函数与必须记录的指标
两个**独立**的 reward function（TRL 会分别记录 `rewards/<函数名>/mean`）：

| 奖励 | 取值 | 说明 |
| :--- | :--- | :--- |
| `accuracy_reward` | 答对 1.0 / 否则 0.0 | 抽取结果（步骤 1 或 2）与金标数值相等 |
| `format_reward` | 含且仅含一个可解析 `\boxed{}` 为 0.1 / 否则 0.0 | 轻量，防止格式奖励压过准确率；总奖励 = 二者之和 |

必须在日志/曲线里分别记录：
- `accuracy_reward` 均值、`format_reward` 均值（确认**不是**格式奖励单独在涨——格式奖励通常几十步内就饱和，准确率奖励才是学习目标；若只有 format 在涨而 accuracy 持平，视为 reward hacking/无效训练）；
- **`zero_std_frac`**：组内奖励标准差为 0 的 group 占比。TRL 内置指标为 `frac_reward_zero_std`（针对总奖励），请 Neon 以 `.venv` 内 trl 1.20.0 的实际字段名为准，**另外自己加一个仅基于 `accuracy_reward` 的 `acc_zero_std_frac`**（自定义 callback 或在 reward 函数里统计）；
- `reward_std`、`kl`、`completions/mean_length`（及 clipped ratio）、`loss`、`grad_norm`；
- 抽样保存的 reasoning traces（每 N 步固定 8 题 × 1 条）。

---

## 4. R4-0：本地 5060 Ti 冒烟（0 credits，先于任何云端花费）

目标：把脚本、奖励、指标、checkpoint/resume 全部在本地调通，云端只负责“跑完整训练”。

1. **基线评测**（`scripts/eval_gsm8k.py`，Neon 新建）
   - `Qwen3-0.6B`：在 100 题评测切片上跑 **pass@1**（greedy，非思考模式）和 **pass@8**（`n=8`，`temperature=0.7`，`top_p=0.95`）；同时记录平均 completion 长度、格式合规率。
   - （可选）108M R2 与 R3 checkpoint 同样评测，预期 pass@8 ≈ 0。
   - 顺带统计**初始 `acc_zero_std_frac`**（训练采样温度下）：0.6B 应明显 <1；108M 应接近 1。
2. **GRPO 冒烟 20–50 步**（`scripts/train_grpo.py`，Neon 新建）
   - `bf16`，`G = num_generations = 4` 或 `8`（先 4，显存够再 8），小 batch（如每步 4–8 个 prompt），`max_completion_length` 256–512。
   - 显存策略：先试 0.6B **全参**微调（bf16 + 8-bit/paged AdamW 或梯度检查点）；放不下则退 **LoRA**（r=16–64，全 linear）。记录实测峰值显存与 s/step，作为云端预算的依据。
   - 生成后端：先用 HF `generate`（最稳）；云端若要提速，评估 trl 的 `use_vllm`（colocate 模式）能否在目标环境安装并通过——**不通过则不要在云端现场折腾**。
   - 验收：`reward_std > 0`（0.6B）、`accuracy_reward` 与 `format_reward` 分别出现在日志里、`zero_std_frac` 可读；**保存 checkpoint → `--resume auto` 续训**成功；中途无 OOM/NaN。
3. **108M 负向对照冒烟**（可选）：同一脚本加载 `runs/r3_dpo/final`（或 `runs/r2_sft/final`），跑 20 步，确认 `acc_zero_std_frac≈1`、`accuracy_reward≈0`，且脚本不崩溃。注意 108M 的 tokenizer 与 0.6B 不同，奖励函数只处理解码后的文本，不依赖 tokenizer。
4. **基准估算**：用实测 s/step 外推云端 RTX PRO 6000 的 steps/小时，填入 `5` 的预算表后再开云端。

产物（建议）：`runs/r4_smoke_qwen3_0p6b/`、`runs/r4_smoke_108m/`、`runs/r4_baseline/eval_*.json`。

---

## 5. R4-1：Higgsfield 云端正式跑（额度内）

### 5.1 预算（1× RTX PRO 6000 96GB，98 credits/h）

当前账本余额 ≈ **260.14 credits** → 约 **2.65h** 可用。**开机前先核实时余额、单价和额度重置/到期时间**（Pro 额度可能在月度重置时刷新或清零，以账本与控制台为准）。

| 项目 | 预计时长 | 预计 credits |
| :--- | ---: | ---: |
| 开机 + bootstrap + 拉模型/数据 | ~0.15h | ~15 |
| `Qwen3-0.6B` 基线（100 题切片 + 完整 test 1,319 题 pass@1） | ~0.15h | ~15 |
| **`Qwen3-0.6B` GRPO 主跑**（上限，按本地实测 s/step 反推 steps） | ≤1.2h | ≤118 |
| `Qwen3-0.6B` 训练后评测（同上） | ~0.1h | ~10 |
| **108M 负向对照**（R3 checkpoint，100–200 步短跑 + 前后评测，可选） | ≤0.3h | ≤30 |
| **合计** | ~1.9h | **~188** |
| 保留缓冲（失败重跑/续训/取回产物） | ≥0.7h | ≥72 |

规则：
- 余额花到 **≤ 60 credits** 时无条件停机并保存产物；
- 优先级：0.6B 主跑 > 0.6B 评测 > 108M 对照；额度紧张则砍 108M 对照（本地冒烟版已够说明现象）；
- 全程 `nohup` 后台、日志落 `runs/r4_*.log`；idle auto-pause 调大，避免长训被中途暂停；
- 跑完确认 checkpoint 与评测 JSON 已落在 `/workspace` 并打包，再停机。

### 5.2 云端命令骨架
沿用 Runbook 的 bootstrap（`0/`1 节）；R4 命令由 Neon 在脚本验证后补充到本文件，不在此预写未验证的长命令。

### 5.3 成功标准与交付物
- **正向（`Qwen3-0.6B`）**：
  - 完整 test（1,319）greedy **pass@1** 的 before/after 对比；目标：相对基线有可见提升（建议以 **≥ +5 个百分点** 作为“明显成功”线，实际阈值以基线实测为准）；
  - 曲线：`accuracy_reward` 上升而 `format_reward` 早饱和；`acc_zero_std_frac` 不塌缩到 ~1；`kl` 有界；`completions/mean_length` 不异常暴涨；
  - 至少 8 条固定题的 before/after 推理 trace，观察是否出现更完整的分步演算/自我验算。
- **负向（108M，可选）**：`acc_zero_std_frac` 长期 ≈ 1，`accuracy_reward≈0`，pass@1 基本不动，说明“全 0 组无梯度”。
- **签收**：在 [R0-R3-ledger.md](./R0-R3-ledger.md) 追加 R4 台账行（日期、硬件、时长、credits、剩余余额、状态），并在本文件末尾补 “R4 签收摘要”（配置、结果、异常与处理、产物路径）。

---

## 6. 产物与目录约定（建议）

```text
track-r/
├── data/gsm8k_eval100.json              # 固定评测切片索引（不入库）
├── scripts/eval_gsm8k.py                # 新：GSM8K 评测（pass@1 / pass@k）
├── scripts/gsm8k_reward.py              # 新：抽取、归一化、accuracy/format 奖励
├── scripts/train_grpo.py                # 新：GRPOTrainer 训练（--resume auto）
└── runs/r4_qwen3_0p6b/  runs/r4_108m/   # checkpoint、metrics.jsonl、traces、eval json
```

---

## 7. 安全与交接

- 交 **Neon** 细化并实现 `scripts/` 下三个新文件；**不要覆盖或修改** R0–R3 已验证脚本与 `configs/`。
- 先本地 R4-0 全部通过，再申请云端开机。
- 数据只用公开 HF 数据集，只读 token；不用 `trust_remote_code=True`；监控只绑 `127.0.0.1`。
- 不要提交 `runs/`、`data/`、大文件；文档改动随代码一起小步提交。

---

## 8. R4 待办清单（给 Neon）

1. [ ] 确认 `~/misc/models/Qwen3-0.6B` 版本（Instruct/Base）与 `enable_thinking=False` 的 chat template 行为，登记到本文件。
2. [ ] 实现 `gsm8k_reward.py` 并用单测覆盖抽取/归一化边界（逗号、小数、分数、多个 boxed、无答案）。
3. [ ] 实现 `eval_gsm8k.py`：固定切片 + pass@1/pass@k + 长度与格式合规率。
4. [ ] 实现 `train_grpo.py`：双 reward function、`acc_zero_std_frac`、trace 抽样、checkpoint/`--resume auto`、`use_kernels=False`、`os._exit(0)` 兜底。
5. [ ] 本地 R4-0 冒烟全部通过，并回填 s/step、显存、预算表。
6. [ ] 云端正式跑 → 评测 → 打包 → 停机 → 台账与签收摘要。

---

## 9. R5（按需）：拉回 checkpoint 并本机 GGUF 对照

- 从 Higgsfield 把 `/workspace/track-r-checkpoints.tar.gz`（1.2 GB，含 `runs/r1_pretrain/final`、`runs/r2_sft/final`、`runs/r3_dpo/final`、三份 `metrics.jsonl`、`probes_r1/r2/r3.json`；**不含** `trainer_state.pt`）拉回 `binma-llm-pc`。
- 用 `scripts/export_gguf.py` 导出 F16 GGUF，`llama-server --host 127.0.0.1 --port 8080 --jinja` 并排跑 `probes.json`，对照 R1 → R2 → R3。
- 若 R4 产出 0.6B GRPO checkpoint，可同样导出对比（Qwen3 架构，通常可直接用 `convert_hf_to_gguf.py`）。
