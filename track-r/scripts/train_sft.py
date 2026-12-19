import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, Qwen3ForCausalLM


def encode_chat_assistant_only(messages, tokenizer, max_len: int):
    input_ids = []
    labels = []
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if not role or content is None:
            continue
        prefix_ids = tokenizer.encode(f"<|im_start|>{role}\n", add_special_tokens=False)
        body_ids = tokenizer.encode(f"{content}<|im_end|>\n", add_special_tokens=False)
        input_ids.extend(prefix_ids + body_ids)
        if role == "assistant":
            labels.extend([-100] * len(prefix_ids) + body_ids)
        else:
            labels.extend([-100] * (len(prefix_ids) + len(body_ids)))
    input_ids = input_ids[:max_len]
    labels = labels[:max_len]
    if not any(t != -100 for t in labels):
        return None
    return input_ids, labels


def load_sft_examples(dataset_name: str, subset: str, max_samples: int, tokenizer, max_len: int):
    ds = load_dataset(dataset_name, name=subset, split="train", streaming=True)
    samples = []
    for row in ds:
        msgs = row.get("messages")
        if not msgs:
            continue
        enc = encode_chat_assistant_only(msgs, tokenizer, max_len)
        if enc is not None:
            samples.append(enc)
        if len(samples) >= max_samples:
            break
    return samples


def collate_batch(batch, pad_id: int):
    max_l = max(len(x[0]) for x in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_l), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_l), dtype=torch.long)
    labels = torch.full((bsz, max_l), -100, dtype=torch.long)
    for i, (ids, lbls) in enumerate(batch):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :n] = 1
        labels[i, :n] = torch.tensor(lbls, dtype=torch.long)
    return input_ids, attention_mask, labels


def get_lr(step: int, max_steps: int, warmup_steps: int, max_lr: float, min_lr: float):
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0))) * (max_lr - min_lr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-from", default="runs/pretrain_smoke/final")
    parser.add_argument("--output-dir", default="runs/sft_smoke")
    parser.add_argument("--dataset", default="HuggingFaceTB/smoltalk")
    parser.add_argument("--subset", default="all")
    parser.add_argument("--max-samples", type=int, default=1000)
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--min-lr", type=float, default=5e-6)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "metrics.jsonl"

    tokenizer = AutoTokenizer.from_pretrained(args.init_from)
    t0 = time.time()
    print(f"[sft] Loading {args.max_samples:,} samples from {args.dataset}/{args.subset}...", flush=True)
    samples = load_sft_examples(args.dataset, args.subset, args.max_samples, tokenizer, args.max_len)
    print(f"[sft] Prepared {len(samples):,} valid conversations in {time.time()-t0:.1f}s", flush=True)

    model = Qwen3ForCausalLM.from_pretrained(args.init_from, torch_dtype=torch.float32, use_kernels=False)
    model.config.use_cache = False
    model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    torch.cuda.reset_peak_memory_stats()

    idx = 0
    for step in range(args.max_steps):
        lr = get_lr(step, args.max_steps, args.warmup_steps, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(args.grad_accum_steps):
            batch = [samples[(idx + j) % len(samples)] for j in range(args.micro_batch_size)]
            idx = (idx + args.micro_batch_size) % len(samples)
            input_ids, attn_mask, labels = collate_batch(batch, tokenizer.pad_token_id)
            input_ids = input_ids.to(device, non_blocking=True)
            attn_mask = attn_mask.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
                loss = out.loss / args.grad_accum_steps
            loss.backward()
            loss_accum += loss.item()

        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        optimizer.step()

        cur_step = step + 1
        if cur_step % args.log_interval == 0 or cur_step == args.max_steps:
            peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
            rec = {"step": cur_step, "sft_loss": round(loss_accum, 4), "lr": round(lr, 7), "gnorm": round(gnorm, 3), "peak_vram_mib": round(peak_mib, 1)}
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[sft] step {cur_step:4d}/{args.max_steps} | loss={loss_accum:.4f} | lr={lr:.2e} | gnorm={gnorm:.2f} | vram={peak_mib:.0f} MiB", flush=True)

    final_dir = out_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"[sft] Saved final checkpoint to {final_dir}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
