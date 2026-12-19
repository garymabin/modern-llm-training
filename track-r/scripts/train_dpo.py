import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, Qwen3ForCausalLM


def encode_last_assistant_only(messages, tokenizer, max_len: int):
    input_ids = []
    labels = []
    last_asst = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=-1)
    if last_asst < 0:
        return None
    for i, msg in enumerate(messages):
        role = msg.get("role", "")
        content = msg.get("content", "")
        if not role or content is None:
            continue
        prefix_ids = tokenizer.encode(f"<|im_start|>{role}\n", add_special_tokens=False)
        body_ids = tokenizer.encode(f"{content}<|im_end|>\n", add_special_tokens=False)
        input_ids.extend(prefix_ids + body_ids)
        if i == last_asst:
            labels.extend([-100] * len(prefix_ids) + body_ids)
        else:
            labels.extend([-100] * (len(prefix_ids) + len(body_ids)))
    input_ids = input_ids[:max_len]
    labels = labels[:max_len]
    if not any(t != -100 for t in labels):
        return None
    return input_ids, labels


def load_dpo_pairs(dataset_name: str, split: str, max_samples: int, tokenizer, max_len: int):
    ds = load_dataset(dataset_name, split=split, streaming=True)
    pairs = []
    for row in ds:
        chosen = encode_last_assistant_only(row.get("chosen", []), tokenizer, max_len)
        rejected = encode_last_assistant_only(row.get("rejected", []), tokenizer, max_len)
        if chosen is not None and rejected is not None:
            pairs.append((chosen, rejected))
        if len(pairs) >= max_samples:
            break
    return pairs


def collate_side(items, pad_id: int, device: str):
    max_l = max(len(x[0]) for x in items)
    bsz = len(items)
    input_ids = torch.full((bsz, max_l), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((bsz, max_l), dtype=torch.long)
    labels = torch.full((bsz, max_l), -100, dtype=torch.long)
    for i, (ids, lbls) in enumerate(items):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
        attn_mask[i, :n] = 1
        labels[i, :n] = torch.tensor(lbls, dtype=torch.long)
    return input_ids.to(device, non_blocking=True), attn_mask.to(device, non_blocking=True), labels.to(device, non_blocking=True)


def seq_logps(model, input_ids, attn_mask, labels):
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    safe_labels = shift_labels.clamp(min=0)
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_lp = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    return (token_lp * mask).sum(dim=-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-from", default="runs/sft_smoke/final")
    parser.add_argument("--output-dir", default="runs/dpo_smoke")
    parser.add_argument("--dataset", default="HuggingFaceH4/ultrafeedback_binarized")
    parser.add_argument("--split", default="train_prefs")
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.1)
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
    print(f"[dpo] Loading {args.max_samples:,} pairs from {args.dataset}/{args.split}...", flush=True)
    pairs = load_dpo_pairs(args.dataset, args.split, args.max_samples, tokenizer, args.max_len)
    print(f"[dpo] Prepared {len(pairs):,} preference pairs in {time.time()-t0:.1f}s", flush=True)

    policy = Qwen3ForCausalLM.from_pretrained(args.init_from, torch_dtype=torch.float32, use_kernels=False)
    policy.config.use_cache = False
    ref = copy.deepcopy(policy).to(device=device, dtype=torch.bfloat16)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    policy.to(device)
    policy.train()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    torch.cuda.reset_peak_memory_stats()

    idx = 0
    for step in range(args.max_steps):
        optimizer.zero_grad(set_to_none=True)
        loss_acc, acc_acc, margin_acc = 0.0, 0.0, 0.0

        for _ in range(args.grad_accum_steps):
            batch = [pairs[(idx + j) % len(pairs)] for j in range(args.micro_batch_size)]
            idx = (idx + args.micro_batch_size) % len(pairs)
            c_ids, c_mask, c_lbl = collate_side([b[0] for b in batch], tokenizer.pad_token_id, device)
            r_ids, r_mask, r_lbl = collate_side([b[1] for b in batch], tokenizer.pad_token_id, device)

            with torch.no_grad():
                ref_c = seq_logps(ref, c_ids, c_mask, c_lbl)
                ref_r = seq_logps(ref, r_ids, r_mask, r_lbl)

            pi_c = seq_logps(policy, c_ids, c_mask, c_lbl)
            pi_r = seq_logps(policy, r_ids, r_mask, r_lbl)

            c_reward = args.beta * (pi_c - ref_c)
            r_reward = args.beta * (pi_r - ref_r)
            margin = c_reward - r_reward
            loss = -F.logsigmoid(margin).mean() / args.grad_accum_steps
            loss.backward()

            loss_acc += loss.item()
            acc_acc += (margin > 0).float().mean().item() / args.grad_accum_steps
            margin_acc += margin.mean().item() / args.grad_accum_steps

        gnorm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0).item()
        optimizer.step()

        cur_step = step + 1
        if cur_step % args.log_interval == 0 or cur_step == args.max_steps:
            peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
            rec = {
                "step": cur_step,
                "dpo_loss": round(loss_acc, 4),
                "reward_acc": round(acc_acc, 3),
                "reward_margin": round(margin_acc, 4),
                "gnorm": round(gnorm, 3),
                "peak_vram_mib": round(peak_mib, 1),
            }
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"[dpo] step {cur_step:4d}/{args.max_steps} | loss={loss_acc:.4f} | "
                f"reward_acc={acc_acc:.2f} | margin={margin_acc:+.3f} | vram={peak_mib:.0f} MiB",
                flush=True,
            )

    final_dir = out_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"[dpo] Saved final checkpoint to {final_dir}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
