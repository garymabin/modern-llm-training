#!/usr/bin/env python3
"""Evaluate a HuggingFace causal LM on GSM8K (fixed 100-item slice or full test set)."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gsm8k_reward import (
    extract_all_boxed,
    extract_gold_answer,
    extract_last_number_diagnostic,
    extract_strict_answer,
    format_gsm8k_prompt,
    is_correct,
    normalize_number,
)


def load_or_create_slice(slice_path: Path, total_size: int, n_samples: int, seed: int) -> list[int]:
    if slice_path.exists():
        data = json.loads(slice_path.read_text())
        return data["indices"]
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(total_size), n_samples))
    slice_path.parent.mkdir(parents=True, exist_ok=True)
    slice_path.write_text(json.dumps({"seed": seed, "n": n_samples, "indices": indices}, indent=2))
    return indices


@torch.no_grad()
def run_generation(
    model,
    tokenizer,
    prompts: list[str],
    golds: list[str],
    batch_size: int,
    max_new_tokens: int,
    k: int,
    temperature: float,
    top_p: float,
):
    device = next(model.parameters()).device
    do_sample = k > 1 or temperature > 0.0
    all_records = []
    n_correct_pass1 = 0
    n_correct_passk = 0
    n_diag_pass1 = 0
    n_format_ok = 0
    n_clipped = 0
    total_completions = 0
    total_comp_tokens = 0
    zero_std_groups = 0
    all_zero_groups = 0
    all_one_groups = 0

    t0 = time.perf_counter()
    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start : start + batch_size]
        batch_golds = golds[start : start + batch_size]
        enc = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=min(1536, getattr(model.config, "max_position_embeddings", 2048) - max_new_tokens),
        ).to(device)
        prompt_len = enc["input_ids"].shape[1]

        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            num_return_sequences=k,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p

        out = model.generate(**enc, **gen_kwargs)
        gen_tokens = out[:, prompt_len:]

        for bi, gold in enumerate(batch_golds):
            group_accs = []
            group_texts = []
            for ki in range(k):
                row_idx = bi * k + ki
                tok_ids = gen_tokens[row_idx]
                # Trim trailing pad tokens
                non_pad = (tok_ids != tokenizer.pad_token_id).nonzero(as_tuple=False)
                n_tok = int(non_pad[-1].item() + 1) if len(non_pad) > 0 else 0
                if n_tok >= max_new_tokens and (n_tok == 0 or int(tok_ids[n_tok - 1].item()) != tokenizer.eos_token_id):
                    n_clipped += 1
                text = tokenizer.decode(tok_ids[:n_tok], skip_special_tokens=True)
                pred = extract_strict_answer(text)
                ok = is_correct(pred, gold)
                boxed = extract_all_boxed(text)
                fmt_ok = len(boxed) == 1 and normalize_number(boxed[0]) is not None

                group_accs.append(1.0 if ok else 0.0)
                group_texts.append(text)
                total_completions += 1
                total_comp_tokens += n_tok
                if fmt_ok:
                    n_format_ok += 1
                if ki == 0:
                    if ok:
                        n_correct_pass1 += 1
                    diag_pred = extract_last_number_diagnostic(text)
                    if is_correct(diag_pred, gold):
                        n_diag_pass1 += 1

            if any(a == 1.0 for a in group_accs):
                n_correct_passk += 1
            if max(group_accs) == min(group_accs):
                zero_std_groups += 1
                if group_accs[0] == 0.0:
                    all_zero_groups += 1
                else:
                    all_one_groups += 1

            all_records.append(
                {
                    "gold": gold,
                    "pass_k": any(a == 1.0 for a in group_accs),
                    "acc_list": group_accs,
                    "sample_0": group_texts[0],
                }
            )

        done = min(start + batch_size, len(prompts))
        if done % max(batch_size * 4, 20) == 0 or done == len(prompts):
            dt = time.perf_counter() - t0
            print(
                f"  [eval k={k}] {done:4d}/{len(prompts)} | "
                f"pass@{k}={n_correct_passk/done:.3f} | fmt={n_format_ok/total_completions:.3f} | "
                f"mean_tok={total_comp_tokens/total_completions:.1f} | {dt:.1f}s",
                flush=True,
            )

    n_q = len(prompts)
    summary = {
        "n_questions": n_q,
        "k": k,
        "temperature": temperature if do_sample else 0.0,
        "max_new_tokens": max_new_tokens,
        "pass_at_1": n_correct_pass1 / n_q,
        f"pass_at_{k}": n_correct_passk / n_q,
        "diag_last_num_pass_at_1": n_diag_pass1 / n_q,
        "format_rate": n_format_ok / max(1, total_completions),
        "mean_completion_tokens": total_comp_tokens / max(1, total_completions),
        "clipped_rate": n_clipped / max(1, total_completions),
        "acc_zero_std_frac": zero_std_groups / n_q,
        "acc_all_zero_frac": all_zero_groups / n_q,
        "acc_all_one_frac": all_one_groups / n_q,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    return summary, all_records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, required=True)
    ap.add_argument("--output", type=str, required=True)
    ap.add_argument("--slice-file", type=str, default="data/gsm8k_eval100.json")
    ap.add_argument("--split-mode", choices=["slice100", "full"], default="slice100")
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--batch-size-greedy", type=int, default=16)
    ap.add_argument("--batch-size-sample", type=int, default=4)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--skip-passk", action="store_true")
    ap.add_argument("--enable-thinking", action="store_true")
    args = ap.parse_args()

    ds = load_dataset("openai/gsm8k", "main", split="test")
    if args.split_mode == "slice100":
        indices = load_or_create_slice(Path(args.slice_file), len(ds), 100, args.seed)
        rows = [ds[i] for i in indices]
    else:
        indices = list(range(len(ds)))
        rows = list(ds)

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        dtype=torch.bfloat16,
        use_kernels=False,
    ).to("cuda").eval()

    prompts = [format_gsm8k_prompt(tok, r["question"], enable_thinking=args.enable_thinking) for r in rows]
    golds = [extract_gold_answer(r["answer"]) for r in rows]

    print(f"[eval] Model={args.model_dir} | mode={args.split_mode} ({len(rows)} Qs) | max_new_tokens={args.max_new_tokens}")
    greedy_summary, greedy_records = run_generation(
        model, tok, prompts, golds,
        batch_size=args.batch_size_greedy,
        max_new_tokens=args.max_new_tokens,
        k=1, temperature=0.0, top_p=1.0,
    )

    sample_summary, sample_records = None, None
    if not args.skip_passk and args.k > 1:
        sample_summary, sample_records = run_generation(
            model, tok, prompts, golds,
            batch_size=args.batch_size_sample,
            max_new_tokens=args.max_new_tokens,
            k=args.k, temperature=args.temperature, top_p=args.top_p,
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_dir": args.model_dir,
        "split_mode": args.split_mode,
        "indices": indices,
        "greedy": greedy_summary,
        "sampled": sample_summary,
        "traces_first8": [
            {"index": indices[i], "question": rows[i]["question"], **greedy_records[i]}
            for i in range(min(8, len(rows)))
        ],
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print("\n=== SUMMARY ===")
    print("Greedy:", json.dumps(greedy_summary, indent=2))
    if sample_summary:
        print(f"Sampled (k={args.k}):", json.dumps(sample_summary, indent=2))
    print(f"Saved -> {out_path}")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
