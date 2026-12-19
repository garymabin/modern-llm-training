# Track R Cloud Runbook (Higgsfield AI: R1 -> R2 -> R3)

## 0. Pre-Launch Discipline & Storage Rules
- **Verify live credit rate & stock before booting**:
  - Preferred: **1x RTX PRO 6000 (96GB, `sm_120`)** at **98 credits/h** (`high` stock, ~13s boot; ~245 credits total for 2.0B R1).
  - For unattended R1 runs, raise or disable idle auto-pause (e.g., `240` min or off) so background `nohup` training is not stopped early.
- **Storage layout (critical)**:
  - **Persistent (`/workspace`, `/__modal/volumes/...`, 382 GiB avail)**: survives stopping the box. Store the repo, `HF_HOME`, `data/`, `runs/`, checkpoints, and final `.tar.gz` here. **Never** create a Python `.venv` inside `/workspace` (unpacking thousands of tiny `.py` files on the network volume is very slow and causes `pip` timeouts).
  - **Ephemeral local SSD (`/opt/venv`, `/root`, `/tmp`)**: fast local NVMe, wiped on stop. Preinstalled with Python 3.12.3, `torch 2.13.0+cu130`, CUDA 13.0, and `triton 3.7.1`. Install HF packages and `gcc`/`python3.12-dev` here on every fresh boot (~25s total).
- **Safety redlines**: only run R0-verified scripts; bind any monitor to `127.0.0.1` only; never use `trust_remote_code=True`; never print `HF_TOKEN` or SSH keys.

## 1. Fast Instance Bootstrap (~25s on Every Fresh Boot)
```bash
set -e

# 1) Unlock torch.compile on container local SSD (~10s, runs as root)
DEBIAN_FRONTEND=noninteractive apt-get update -qq && \
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq gcc g++ python3.12-dev > /dev/null

# 2) Install HF training stack into preinstalled local SSD /opt/venv (~15s, reuses torch 2.13.0+cu130)
/opt/venv/bin/pip install -q --no-cache-dir \
  transformers datasets tokenizers trl accelerate safetensors sentencepiece protobuf

# 3) Put repo and HF cache on persistent /workspace
export HF_HOME=/workspace/.cache/huggingface
mkdir -p "$HF_HOME"
if [ ! -d /workspace/modern-llm-training ]; then
  git clone https://github.com/garymabin/modern-llm-training.git /workspace/modern-llm-training
else
  git -C /workspace/modern-llm-training pull --ff-only
fi
cd /workspace/modern-llm-training/track-r
mkdir -p runs
```
*(Optional: set `export HF_TOKEN=...` in-session without echoing it to avoid unauthenticated HF Hub rate limits.)*

## 2. Prepare 2.0B Pretrain Shards (~4 GB on `/workspace`, ~25–30 min)
Remote exec calls time out at 60–90s, so always launch sharding and training in the background with `nohup`:
```bash
export HF_HOME=/workspace/.cache/huggingface
cd /workspace/modern-llm-training/track-r
nohup /opt/venv/bin/python3 scripts/prepare_pretrain_data.py \
  --output-dir data/pretrain_2b \
  --val-tokens 10000000 \
  --train-tokens 2000000000 \
  --shard-tokens 100000000 \
  > runs/prepare_2b.log 2>&1 &
echo "PID=$!"
```
Monitor progress: `tail -n 30 runs/prepare_2b.log` (script flushes and exits cleanly via `os._exit(0)` to avoid Python 3.12 streaming teardown hangs).

## 3. R1: Pretrain ~108M Qwen3 (2.0B tokens @ 262,144 tok/step = 7,630 steps)
Verified on 1x RTX PRO 6000 with `--compile`: **~281k tok/s**, **~19.3 GiB peak VRAM**, **~1.98h (~194 credits)**.
```bash
export HF_HOME=/workspace/.cache/huggingface
cd /workspace/modern-llm-training/track-r
nohup /opt/venv/bin/python3 scripts/train_pretrain.py \
  --data-dir data/pretrain_2b \
  --output-dir runs/r1_pretrain \
  --seq-len 1024 \
  --micro-batch-size 32 \
  --grad-accum-steps 8 \
  --max-steps 7630 \
  --warmup-steps 300 \
  --lr 6e-4 --min-lr 6e-5 \
  --eval-interval 250 --save-interval 1000 \
  --resume auto --compile \
  > runs/r1_pretrain.log 2>&1 &
echo "PID=$!"
```
Monitor progress: `tail -n 30 runs/r1_pretrain.log` and `nvidia-smi`.

## 4. R2: SFT (50K SmolTalk, Assistant-Only Loss)
50,000 samples / (16 * 4 = 64) = ~781 steps/epoch -> 2 epochs = 1,560 steps:
```bash
export HF_HOME=/workspace/.cache/huggingface
cd /workspace/modern-llm-training/track-r
nohup /opt/venv/bin/python3 scripts/train_sft.py \
  --init-from runs/r1_pretrain/final \
  --output-dir runs/r2_sft \
  --max-samples 50000 \
  --micro-batch-size 16 --grad-accum-steps 4 \
  --max-steps 1560 --warmup-steps 80 \
  --lr 5e-5 --min-lr 5e-6 --log-interval 50 \
  > runs/r2_sft.log 2>&1 &
echo "PID=$!"
```

## 5. R3: DPO (10K UltraFeedback, beta=0.1)
10,000 pairs / (8 * 4 = 32) = 312 steps (1 epoch):
```bash
export HF_HOME=/workspace/.cache/huggingface
cd /workspace/modern-llm-training/track-r
nohup /opt/venv/bin/python3 scripts/train_dpo.py \
  --init-from runs/r2_sft/final \
  --output-dir runs/r3_dpo \
  --max-samples 10000 \
  --micro-batch-size 8 --grad-accum-steps 4 \
  --max-steps 312 --lr 1e-5 --beta 0.1 --log-interval 20 \
  > runs/r3_dpo.log 2>&1 &
echo "PID=$!"
```

## 6. Run Fixed Probes Across All 3 Stages
```bash
cd /workspace/modern-llm-training/track-r
/opt/venv/bin/python3 scripts/eval_probes.py --model-dir runs/r1_pretrain/final --output runs/r1_pretrain/probes_r1.json
/opt/venv/bin/python3 scripts/eval_probes.py --model-dir runs/r2_sft/final      --output runs/r2_sft/probes_r2.json
/opt/venv/bin/python3 scripts/eval_probes.py --model-dir runs/r3_dpo/final      --output runs/r3_dpo/probes_r3.json
```

## 7. Package to `/workspace`, Stop Instance Immediately, & Export Locally
```bash
cd /workspace/modern-llm-training/track-r
tar -czf /workspace/track-r-checkpoints.tar.gz \
  runs/r1_pretrain/final runs/r1_pretrain/metrics.jsonl runs/r1_pretrain/probes_r1.json \
  runs/r2_sft/final      runs/r2_sft/metrics.jsonl      runs/r2_sft/probes_r2.json \
  runs/r3_dpo/final      runs/r3_dpo/metrics.jsonl      runs/r3_dpo/probes_r3.json
ls -lh /workspace/track-r-checkpoints.tar.gz
tar -tzf /workspace/track-r-checkpoints.tar.gz | head -n 20
```
1. Verify `/workspace/track-r-checkpoints.tar.gz` is intact on persistent storage (and transfer back to `binma-llm-pc`).
2. **Immediately stop the Higgsfield AI instance** to halt per-second billing.
3. Back on `binma-llm-pc`, export all 3 checkpoints with `python scripts/export_gguf.py` and compare side-by-side via `llama-server` (`--host 127.0.0.1 --port 8080 --jinja`).

## 8. Reference: Verified Sanity Check Benchmarks (2026-12-19, 1x RTX PRO 6000)
- **Measured setup**: `107.76M Qwen3ForCausalLM`, `seq_len=1024`, fp32 master weights + bf16 autocast + fused AdamW (`32.37 credits` spent for full sanity check).

| Mode | `micro_batch_size` | Throughput (`tok/s`) | Peak VRAM | Speedup vs 5060 Ti (`26.9k tok/s`) |
| :--- | :--- | :--- | :--- | :--- |
| Eager | 8 | 143,993 | 9,234 MiB | 5.3x |
| Eager | 16 | 141,157 | 16,945 MiB | 5.2x |
| Eager | 32 | 126,073 | 32,360 MiB | 4.7x |
| Eager | 64 | 121,188 | 63,165 MiB | 4.5x |
| **`torch.compile`** | **32** | **281,086** | **19,338 MiB** | **10.4x (40% lower VRAM)** |

- **HF Streaming (`fineweb-edu` `sample-10BT`, unauthenticated)**: `1,075 docs/s` (`3,000 docs` / `14.47M chars` in `2.79s`).
- **R1 Budget Projection (`torch.compile` @ ~281k tok/s, 98 credits/h)**:
  - **1.5B tokens**: ~1.48h training (~145 credits) + ~20–25m sharding (~35–40 credits) ≈ **~185 credits**
  - **2.0B tokens**: ~1.98h training (~194 credits) + ~25–30m sharding (~45–50 credits) ≈ **~245 credits**
