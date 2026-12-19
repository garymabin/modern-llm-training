import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM


class MemmapDataset:
    def __init__(self, data_dir: Path, split: str):
        meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
        self.dtype = np.dtype(meta["dtype"])
        if split == "val":
            files = [data_dir / meta["val_file"]]
        else:
            files = [data_dir / s["file"] for s in meta["train_shards"]]
        self.arrays = [np.memmap(p, dtype=self.dtype, mode="r") for p in files]
        self.lengths = [len(a) for a in self.arrays]
        self.total_tokens = sum(self.lengths)
        self.probs = np.array(self.lengths, dtype=np.float64) / self.total_tokens

    def sample_batch(self, batch_size: int, seq_len: int, rng: np.random.Generator) -> torch.Tensor:
        xs = np.empty((batch_size, seq_len), dtype=np.int64)
        shard_ids = rng.choice(len(self.arrays), size=batch_size, p=self.probs)
        for i, sid in enumerate(shard_ids):
            arr = self.arrays[sid]
            max_start = len(arr) - seq_len
            start = int(rng.integers(0, max_start))
            xs[i] = arr[start : start + seq_len].astype(np.int64)
        return torch.from_numpy(xs)


def get_lr(step: int, max_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def evaluate(model, val_ds: MemmapDataset, batch_size: int, seq_len: int, eval_batches: int, device: str):
    model.eval()
    rng = np.random.default_rng(12345)
    losses = []
    for _ in range(eval_batches):
        batch = val_ds.sample_batch(batch_size, seq_len, rng).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=batch, labels=batch)
        losses.append(out.loss.item())
    model.train()
    val_loss = float(np.mean(losses))
    val_ppl = math.exp(min(val_loss, 20.0))
    return val_loss, val_ppl


def save_checkpoint(out_dir: Path, name: str, model, tokenizer, optimizer, step: int, tokens_seen: int, best_val: float):
    ckpt_dir = out_dir / name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    raw_model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    torch.save(
        {
            "step": step,
            "tokens_seen": tokens_seen,
            "best_val_loss": best_val,
            "optimizer": optimizer.state_dict(),
        },
        ckpt_dir / "trainer_state.pt",
    )
    print(f"[ckpt] Saved {ckpt_dir}", flush=True)


def find_latest_checkpoint(out_dir: Path) -> Path | None:
    ckpts = sorted(out_dir.glob("checkpoint_step_*"))
    return ckpts[-1] if ckpts else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/model_108m.json")
    parser.add_argument("--tokenizer-dir", default="tokenizer")
    parser.add_argument("--data-dir", default="data/pretrain_smoke")
    parser.add_argument("--output-dir", default="runs/pretrain_smoke")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--save-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", default="")
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = "cuda"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "metrics.jsonl"

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    train_ds = MemmapDataset(Path(args.data_dir), "train")
    val_ds = MemmapDataset(Path(args.data_dir), "val")

    resume_path = None
    if args.resume == "auto":
        resume_path = find_latest_checkpoint(out_dir)
    elif args.resume:
        resume_path = Path(args.resume)

    if resume_path and resume_path.exists():
        print(f"[resume] Loading model & trainer state from {resume_path}", flush=True)
        model = Qwen3ForCausalLM.from_pretrained(resume_path, torch_dtype=torch.float32, use_kernels=False)
        model.config.use_cache = False
    else:
        cfg = Qwen3Config(**json.loads(Path(args.config).read_text(encoding="utf-8")))
        cfg.use_cache = False
        model = Qwen3ForCausalLM(cfg)

    model.to(device)
    if args.compile:
        model = torch.compile(model)

    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=True,
    )

    start_step = 0
    tokens_seen = 0
    best_val = float("inf")
    if resume_path and (resume_path / "trainer_state.pt").exists():
        state = torch.load(resume_path / "trainer_state.pt", map_location=device, weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
        tokens_seen = int(state["tokens_seen"])
        best_val = float(state["best_val_loss"])
        print(f"[resume] Resumed at step={start_step}, tokens_seen={tokens_seen:,}, best_val={best_val:.4f}", flush=True)

    tokens_per_step = args.micro_batch_size * args.grad_accum_steps * args.seq_len
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"[init] params={total_params/1e6:.2f}M | tokens/step={tokens_per_step:,} | "
        f"steps={start_step}->{args.max_steps} | train_pool={train_ds.total_tokens:,} | val={val_ds.total_tokens:,}",
        flush=True,
    )

    torch.cuda.reset_peak_memory_stats()
    model.train()
    t_run_start = time.time()
    t_interval = time.time()
    interval_tokens = 0
    step_throughputs = []

    for step in range(start_step, args.max_steps):
        lr = get_lr(step, args.max_steps, args.warmup_steps, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0

        for micro in range(args.grad_accum_steps):
            rng = np.random.default_rng(args.seed + step * 1000 + micro)
            batch = train_ds.sample_batch(args.micro_batch_size, args.seq_len, rng).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=batch, labels=batch)
                loss = out.loss / args.grad_accum_steps
            loss.backward()
            loss_accum += loss.item()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item()
        optimizer.step()

        cur_step = step + 1
        tokens_seen += tokens_per_step
        interval_tokens += tokens_per_step

        if cur_step % args.log_interval == 0 or cur_step == args.max_steps:
            torch.cuda.synchronize()
            dt = time.time() - t_interval
            tps = interval_tokens / max(dt, 1e-6)
            step_throughputs.append(tps)
            peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
            rec = {
                "step": cur_step,
                "tokens_seen": tokens_seen,
                "train_loss": round(loss_accum, 4),
                "lr": round(lr, 7),
                "grad_norm": round(grad_norm, 4),
                "tok_per_sec": round(tps, 1),
                "peak_vram_mib": round(peak_mib, 1),
                "elapsed_s": round(time.time() - t_run_start, 1),
            }
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"step {cur_step:5d}/{args.max_steps} | loss={loss_accum:.4f} | lr={lr:.2e} | "
                f"gnorm={grad_norm:.2f} | {tps:,.0f} tok/s | vram={peak_mib:.0f} MiB",
                flush=True,
            )
            t_interval = time.time()
            interval_tokens = 0

        if cur_step % args.eval_interval == 0 or cur_step == args.max_steps:
            val_loss, val_ppl = evaluate(model, val_ds, args.micro_batch_size, args.seq_len, args.eval_batches, device)
            is_best = val_loss < best_val
            if is_best:
                best_val = val_loss
            rec = {
                "step": cur_step,
                "tokens_seen": tokens_seen,
                "val_loss": round(val_loss, 4),
                "val_ppl": round(val_ppl, 2),
            }
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[eval] step {cur_step:5d} | val_loss={val_loss:.4f} | val_ppl={val_ppl:.2f}", flush=True)

        if cur_step % args.save_interval == 0:
            save_checkpoint(out_dir, f"checkpoint_step_{cur_step:06d}", model, tokenizer, optimizer, cur_step, tokens_seen, best_val)

    save_checkpoint(out_dir, "final", model, tokenizer, optimizer, args.max_steps, tokens_seen, best_val)

    avg_tps = float(np.mean(step_throughputs)) if step_throughputs else 0.0
    peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    print("\n=== Pretrain Smoke Summary ===")
    print(f"Final step: {args.max_steps} | Tokens seen: {tokens_seen:,} | Best val_loss: {best_val:.4f}")
    print(f"Avg throughput (5060 Ti): {avg_tps:,.0f} tok/s | Peak VRAM: {peak_mib:.1f} MiB")
    if avg_tps > 0:
        for target_b in (1.5, 2.0):
            target_tok = int(target_b * 1e9)
            steps_256k = math.ceil(target_tok / 262_144)
            hrs_5060 = target_tok / avg_tps / 3600
            print(f"  {target_b:.1f}B tokens @ 262K tok/step = {steps_256k:,} steps | ~{hrs_5060:.1f}h on 5060 Ti (baseline)")


if __name__ == "__main__":
    main()
