# Track R Execution Ledger

## 1. Credit & Budget Ledger (Higgsfield AI Pro)

| Date (UTC) | Stage | Hardware | Duration | Credits Spent | Remaining Balance | Status |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| 2026-12-18 | R0 End-to-End Smoke | Local RTX 5060 Ti 16GB | ~20m | 0.00 | 610.00 | Completed |
| 2026-12-19 | R1 Cloud Sanity Check | 1x RTX PRO 6000 (98 cr/h) | 19m 49s | 32.37 | 577.63 | Completed (Stopped) |
| 2026-12-20 | R1 Sharding + 2.0B Pretrain | 1x RTX PRO 6000 (98 cr/h) | 2h 59m 55s | 293.87 | 283.76 | Completed (Stopped) |
| TBD (Next) | R2 SFT + R3 DPO + Probes | 1x RTX PRO 6000 (98 cr/h) | Est. ~25–35m | Est. ~40–55 | Est. ~230+ | Pending |

## 2. Completed Milestones

### R0: Local Pipeline Verification (`binma-llm-pc`, 2026-12-18)
- **Model**: `Qwen3ForCausalLM` (`configs/model_108m.json`, `768x12`, GQA `12/4`, `head_dim=64`, SwiGLU `2304`, `vocab_size=32768`, tied embeddings) = **107,761,920 params (107.76M)**.
- **Tokenizer**: 32K ByteLevel BPE trained on 200K FineWeb-Edu docs (`<|endoftext|>=0`, `<|im_start|>=1`, `<|im_end|>=2`, ChatML template).
- **Smoke Runs**: 200-step pretrain (`val_loss=6.5179`, `val_ppl=677.15`, `26,919 tok/s`, `--resume auto` verified) + 50-step SmolTalk SFT + 50-step UltraFeedback DPO + F16 GGUF export (`scripts/export_gguf.py`) verified on `llama-server` (`1,191.2 tok/s` decode).

### R1: Full 2.0B Pretraining (Higgsfield AI RTX PRO 6000, 2026-12-19/20)
- **Data Sharding (`data/pretrain_2b`, 3.8 GB on `/workspace`)**: `val.bin` (10M tokens) + 20 shards x 100M tokens (`train_0000.bin`..`train_0019.bin`, 2.0B `uint16` tokens) completed in **579.5s (9m 39s)** (~3.7M tok/s).
- **Pretrain Config**: `seq_len=1024`, `micro_batch_size=32`, `grad_accum_steps=8` (`262,144 tok/step`), `max_steps=7630`, `warmup_steps=300`, `lr=6e-4 -> 6e-5`, fp32 master + bf16 autocast + fused AdamW + `--compile`.
- **Throughput & Memory**: Avg **`226,336 tok/s`** (~8.4x faster than local 5060 Ti), Peak VRAM **`20,012.8 MiB`**.
- **Validation Curve**:

| Step | Tokens Seen | `val_loss` | `val_ppl` | Checkpoint |
| ---: | ---: | ---: | ---: | :--- |
| 250 | 65.5M | 5.5380 | 254.18 | — |
| 500 | 131.1M | 4.4342 | 84.28 | — |
| 750 | 196.6M | 4.0612 | 58.04 | — |
| 1000 | 262.1M | 3.8836 | 48.60 | `checkpoint_step_001000` |
| 3500 | 917.5M | 3.4190 | 30.54 | — |
| 5000 | 1.31B | 3.3210 | 27.69 | `checkpoint_step_005000` |
| 6000 | 1.57B | 3.2771 | 26.50 | `checkpoint_step_006000` |
| 7000 | 1.84B | 3.2506 | 25.81 | `checkpoint_step_007000` |
| 7500 | 1.97B | 3.2428 | 25.61 | — |
| **7630 (Final)** | **2.00B** | **3.2416** | **25.57** | **`runs/r1_pretrain/final`** |

## 3. Persisted Artifacts on Higgsfield `/workspace`
- `/workspace/modern-llm-training/track-r/data/pretrain_2b/` (`3.8 GB`, 20 train shards + `val.bin`)
- `/workspace/modern-llm-training/track-r/runs/r1_pretrain/` (`9.7 GB`, `checkpoint_step_001000`..`007000`, `final/`, `metrics.jsonl`)
- `/workspace/modern-llm-training/track-r/runs/r1_pretrain/final/` (`1.3 GB`, `model.safetensors` 412M, `config.json`, `tokenizer.json`, `chat_template.jinja`, `trainer_state.pt` 823M)

## 4. Tomorrow's Resume Checklist (R2 -> R3 -> Probes -> Export)
- [ ] Rent 1x **RTX PRO 6000** (98 credits/h, `auto_pause_minutes=60`) and run ~49s bootstrap (`apt-get gcc g++ python3.12-dev` + HF stack into container local SSD `/opt/venv`).
- [ ] **Milestone 4 (R2 SFT)**: Run `scripts/train_sft.py` from `runs/r1_pretrain/final` on 50K SmolTalk (`1,560 steps`, assistant-only loss) -> `runs/r2_sft/final`.
- [ ] **Milestone 5 (R3 DPO)**: Run `scripts/train_dpo.py` from `runs/r2_sft/final` on 10K UltraFeedback (`312 steps`, `beta=0.1`) -> `runs/r3_dpo/final`.
- [ ] **Milestone 6 (Probes)**: Run `scripts/eval_probes.py` on R1, R2, and R3 final checkpoints and compare outputs side-by-side.
- [ ] **Milestone 7 (Package & Stop)**: Archive final checkpoints + metrics + probe JSONs to `/workspace/track-r-checkpoints.tar.gz`, verify `tar -tzf`, **stop instance immediately**, and pull back to `binma-llm-pc` for F16 GGUF export (`scripts/export_gguf.py`).
