# Track R Execution Ledger

## 1. Credit & Budget Ledger (Higgsfield AI Pro)

| Date (UTC) | Stage | Hardware | Duration | Credits Spent | Remaining Balance | Status |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| 2026-12-18 | R0 End-to-End Smoke | Local RTX 5060 Ti 16GB | ~20m | 0.00 | 610.00 | Completed |
| 2026-12-19 | R1 Cloud Sanity Check | 1x RTX PRO 6000 (98 cr/h) | 19m 49s | 32.37 | 577.63 | Completed (Stopped) |
| 2026-12-20 | R1 Sharding + 2.0B Pretrain | 1x RTX PRO 6000 (98 cr/h) | 2h 59m 55s | 293.87 | 283.76 | Completed (Stopped) |
| 2026-12-20 | R2 SFT + R3 DPO + Probes + Pack | 1x RTX PRO 6000 (98 cr/h) | 45m 04s | 73.62 | ~260.14 | Completed (Stopped) |

*(Note: Balance jumped +50.00 credits between R1 and R2 sessions due to account balance update/reset; remaining balance after R3 is ~260.14 credits.)*

## 2. Completed Stages

### R0: Local Pipeline Verification (`binma-llm-pc`, 2026-12-18)
- **Model**: `Qwen3ForCausalLM` (`configs/model_108m.json`: `768x12`, GQA `12/4`, `head_dim=64`, SwiGLU `2304`, `vocab_size=32768`, tied embeddings) = **107,761,920 params (107.76M)**.
- **Tokenizer**: 32K ByteLevel BPE trained on 200K FineWeb-Edu docs (`<|endoftext|>=0`, `<|im_start|>=1`, `<|im_end|>=2`, ChatML template).
- **Smoke Runs**: 200-step pretrain (`val_loss=6.5179`, `val_ppl=677.15`, `26,919 tok/s`, `--resume auto` verified) + 50-step SmolTalk SFT + 50-step UltraFeedback DPO + F16 GGUF export (`scripts/export_gguf.py`) verified on `llama-server` (`1,191.2 tok/s` decode).

### R1: Full 2.0B Pretraining (Higgsfield AI 1x RTX PRO 6000, 2026-12-19/20)
- **Sharding (`data/pretrain_2b`, 3.8 GB on `/workspace`)**: `val.bin` (10M) + 20 x 100M train shards (2.0B `uint16` tokens) in **579.5s (9m 39s)** (~3.7M tok/s).
- **Config**: `seq_len=1024`, `micro_batch_size=32`, `grad_accum_steps=8` (`262,144 tok/step`), `max_steps=7630`, `warmup_steps=300`, `lr=6e-4 -> 6e-5`, fp32 master + bf16 autocast + fused AdamW + `--compile`.
- **Performance**: Avg **`226,336 tok/s`** (~8.4x faster than local 5060 Ti), Peak VRAM **`20,012.8 MiB`**.
- **Final Validation**: **`val_loss=3.2416`**, **`val_ppl=25.57`** (`2,000,158,720 tokens`).

### R2: SFT (50K SmolTalk, Assistant-Only Loss, 2026-12-20)
- **Config**: Initialized from `runs/r1_pretrain/final`, `micro_batch_size=16`, `grad_accum_steps=4`, `max_steps=1560`, `warmup_steps=80`, `lr=5e-5 -> 5e-6`.
- **Results**: Loss **`2.0862 -> 1.5070`** (min `1.3403`), `gnorm` steady `0.63-0.78`, Peak VRAM **`19,124 MiB`**.
- **Behavior Shift**: Unlocked ChatML format, first-person assistant persona, Markdown headers/lists, and `<|im_end|>` stopping (`bound_1` stopped cleanly at 58 tokens).

### R3: DPO (10K UltraFeedback, `beta=0.1`, 2026-12-20)
- **Config**: Initialized from `runs/r2_sft/final`, `micro_batch_size=8`, `grad_accum_steps=4`, `max_steps=312`, `lr=1e-5`, `beta=0.1`.
- **Results**: `reward_acc` `0.44-0.66` (peak `0.66`, `margin=+0.504` at step 300; final `loss=0.7395`, `margin=+0.197`), Peak VRAM **`16,547 MiB`**.
- **Behavior Shift**: Stronger structured/list framing and noticeable length bias (`bound_1` stretched from 58 to 64 tokens); safety prompt shifted toward defensive wording (`"Crafting a secure and efficient lock..."`).

## 3. Probe Comparison Takeaways (R1 -> R2 -> R3)
- **R1 -> R2 (Qualitative Leap)**: Base model only did web text continuation (`fact_1`: Paris) and looped on ChatML tags (`inquires`). SFT taught dialogue roles, structured lists (`chat_3`), and stopping (`<|im_end|>`).
- **R2 -> R3 (Classic Small-Model DPO Traits)**: Preference tuning increased intro framing and verbosity (length bias from UltraFeedback chosen pairs) while softening lockpicking refusal/tone. Neither SFT nor DPO fixes 108M arithmetic (`17 * 24`) or future factual hallucination (`2029 Nobel Prize`).
- **Roleplay Leak**: `chat_1` ("Who are you?") answered as a military veteran named Jack, reflecting SmolTalk roleplay mix in a 108M model.

## 4. Persisted Artifacts on Higgsfield `/workspace`
- **Archive**: `/workspace/track-r-checkpoints.tar.gz` (**1.2 GB**, verified via `tar -tzf`: contains `runs/r1_pretrain/final`, `runs/r2_sft/final`, `runs/r3_dpo/final`, all 3 `metrics.jsonl`, and `probes_r1/r2/r3.json`; `trainer_state.pt` excluded from archive).
- **Raw Folders**: `/workspace/modern-llm-training/track-r/data/pretrain_2b/` (`3.8 GB`), `runs/r1_pretrain/` (`9.7 GB`), `runs/r2_sft/`, `runs/r3_dpo/`.
- **Local Export**: Deferred by choice (probe comparisons complete; checkpoints remain persisted in `/workspace`).

## 5. Next Ideas (Optional)
- Pull `/workspace/track-r-checkpoints.tar.gz` to `binma-llm-pc` and export F16 GGUFs with `scripts/export_gguf.py` whenever needed.
- **R4 (After next credit cycle)**: GSM8K GRPO / RLVR experiments to test verifiable reasoning rewards beyond SFT/DPO.
