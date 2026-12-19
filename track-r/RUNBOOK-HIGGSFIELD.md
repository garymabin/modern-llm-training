# Track R Cloud Runbook (Higgsfield R1 -> R2 -> R3)

## 0. Pre-Launch Discipline
- Verify live Higgsfield credit rate & stock before booting:
  - Preferred: **RTX PRO 6000 (96GB)** (~98 credits/h, ~6.2h cap for 610 credits) or **B200 (192GB)** (~176 credits/h, ~3.4h cap).
- Only run pre-verified R0 scripts. Never expose public ports (bind any monitor to `127.0.0.1` only). Never use `trust_remote_code=True`.

## 1. Instance Bootstrap
~~bash
git clone <YOUR_MODERN_LLM_TRAINING_REPO_URL> ~/modern-llm-training
cd ~/modern-llm-training
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install "transformers>=4.51.0" datasets tokenizers trl accelerate safetensors sentencepiece protobuf numpy
cd track-r
~~
*(Set read-only HF auth via `hf auth login` or `~/.cache/huggingface/token` without printing the token.)*

## 2. Prepare 2.0B Pretrain Shards (~4 GB on disk)
~~bash
python scripts/prepare_pretrain_data.py \
  --output-dir data/pretrain_2b \
  --val-tokens 10000000 \
  --train-tokens 2000000000 \
  --shard-tokens 100000000
~~

## 3. R1: Pretrain ~108M Qwen3 (2.0B tokens @ 262K tok/step = 7,630 steps)
~~bash
# On 96GB/192GB GPU: micro_batch=32, grad_accum=8, seq_len=1024 -> 262,144 tok/step
# Drop --compile if Python.h/Triton is unavailable in the container image
python scripts/train_pretrain.py \
  --data-dir data/pretrain_2b \
  --output-dir runs/r1_pretrain \
  --seq-len 1024 \
  --micro-batch-size 32 \
  --grad-accum-steps 8 \
  --max-steps 7630 \
  --warmup-steps 300 \
  --lr 6e-4 --min-lr 6e-5 \
  --eval-interval 250 --save-interval 1000 \
  --resume auto --compile
~~

## 4. R2: SFT (50K SmolTalk, assistant-only loss)
~~bash
# 50,000 samples / (16 * 4 = 64) = ~781 steps/epoch -> 2 epochs = 1,560 steps
python scripts/train_sft.py \
  --init-from runs/r1_pretrain/final \
  --output-dir runs/r2_sft \
  --max-samples 50000 \
  --micro-batch-size 16 --grad-accum-steps 4 \
  --max-steps 1560 --warmup-steps 80 \
  --lr 5e-5 --min-lr 5e-6 --log-interval 50
~~

## 5. R3: DPO (10K UltraFeedback, beta=0.1)
~~bash
# 10,000 pairs / (8 * 4 = 32) = 312 steps (1 epoch)
python scripts/train_dpo.py \
  --init-from runs/r2_sft/final \
  --output-dir runs/r3_dpo \
  --max-samples 10000 \
  --micro-batch-size 8 --grad-accum-steps 4 \
  --max-steps 312 --lr 1e-5 --beta 0.1 --log-interval 20
~~

## 6. Run Fixed Probes Across All 3 Stages
~~bash
python scripts/eval_probes.py --model-dir runs/r1_pretrain/final --output runs/r1_pretrain/probes_r1.json
python scripts/eval_probes.py --model-dir runs/r2_sft/final      --output runs/r2_sft/probes_r2.json
python scripts/eval_probes.py --model-dir runs/r3_dpo/final      --output runs/r3_dpo/probes_r3.json
~~

## 7. Package, Pull Back to `binma-llm-pc`, & Terminate Instance Immediately
~~bash
tar -czf ~/track-r-checkpoints.tar.gz \
  runs/r1_pretrain/final runs/r1_pretrain/metrics.jsonl runs/r1_pretrain/probes_r1.json \
  runs/r2_sft/final      runs/r2_sft/metrics.jsonl      runs/r2_sft/probes_r2.json \
  runs/r3_dpo/final      runs/r3_dpo/metrics.jsonl      runs/r3_dpo/probes_r3.json
ls -lh ~/track-r-checkpoints.tar.gz
~~
1. Transfer `~/track-r-checkpoints.tar.gz` to `binma-llm-pc` (or verify it is saved on persistent Higgsfield storage) and confirm `tar -tzf` succeeds.
2. **Immediately stop/terminate the Higgsfield instance** to stop credit billing.
3. Back on `binma-llm-pc`, convert all 3 checkpoints with `python scripts/export_gguf.py` and compare side-by-side on `probes.json`.
