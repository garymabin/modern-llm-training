#!/usr/bin/env python3
"""
R4: GSM8K GRPO / RLVR training script (trl 1.20.0 + transformers 5.x).
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, TrainerCallback

_orig_from_pretrained = PreTrainedModel.from_pretrained.__func__

@classmethod
def _no_kernels_from_pretrained(cls, *a, **kw):
    kw.setdefault("use_kernels", False)
    return _orig_from_pretrained(cls, *a, **kw)

PreTrainedModel.from_pretrained = _no_kernels_from_pretrained
import sysconfig
from trl import GRPOConfig, GRPOTrainer
import trl.kernels.chunked_logprob as _clp

if not (Path(sysconfig.get_path("include") or "") / "Python.h").exists():
    _clp._TRITON_AVAILABLE = False
    print("[init] Python.h not found -> using TRL pure-PyTorch chunked logprob fallback", flush=True)

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import gsm8k_reward as gr


def score_accuracy(completions: list[Any], golds: list[str]) -> list[float]:
    scores: list[float] = []
    for comp, gold in zip(completions, golds):
        text = gr.completion_to_text(comp)
        pred = gr.extract_strict_answer(text)
        scores.append(1.0 if gr.is_correct(pred, gold) else 0.0)
    return scores


def score_format(completions: list[Any]) -> list[float]:
    scores: list[float] = []
    for comp in completions:
        text = gr.completion_to_text(comp)
        boxed = gr.extract_all_boxed(text)
        ok = len(boxed) == 1 and gr.normalize_number(boxed[0]) is not None
        scores.append(0.1 if ok else 0.0)
    return scores


def find_latest_checkpoint(output_dir: Path) -> str | None:
    if not output_dir.exists():
        return None
    ckpts: list[tuple[int, Path]] = []
    for p in output_dir.iterdir():
        if p.is_dir():
            m = re.fullmatch(r"checkpoint-(\d+)", p.name)
            if m:
                ckpts.append((int(m.group(1)), p))
    if not ckpts:
        return None
    ckpts.sort(key=lambda x: x[0])
    return str(ckpts[-1][1])


class AccuracyOnlyStats:
    """Tracks accuracy-only group variance independently of format_reward."""

    def __init__(self, num_generations: int) -> None:
        self.num_generations = max(1, int(num_generations))
        self._zero_std = 0
        self._all_zero = 0
        self._all_one = 0
        self._groups = 0
        self._sum = 0.0
        self._count = 0

    def record(self, scores: list[float]) -> None:
        g = self.num_generations
        self._sum += sum(scores)
        self._count += len(scores)
        if g <= 1 or len(scores) < g:
            return
        n_groups = len(scores) // g
        for i in range(n_groups):
            grp = scores[i * g : (i + 1) * g]
            self._groups += 1
            if all(s == grp[0] for s in grp):
                self._zero_std += 1
                if grp[0] <= 0.0:
                    self._all_zero += 1
                elif grp[0] >= 1.0:
                    self._all_one += 1

    def pop_summary(self) -> dict[str, float]:
        if self._groups == 0:
            return {}
        out = {
            "acc_zero_std_frac": round(self._zero_std / self._groups, 4),
            "acc_all_zero_frac": round(self._all_zero / self._groups, 4),
            "acc_all_one_frac": round(self._all_one / self._groups, 4),
            "acc_mean_batch": round(self._sum / max(1, self._count), 4),
            "acc_groups_logged": float(self._groups),
        }
        self._zero_std = 0
        self._all_zero = 0
        self._all_one = 0
        self._groups = 0
        self._sum = 0.0
        self._count = 0
        return out


class GRPOMetricsAndTraceCallback(TrainerCallback):
    def __init__(
        self,
        output_dir: Path,
        acc_stats: AccuracyOnlyStats,
        tokenizer: Any,
        trace_items: list[dict[str, Any]],
        trace_every: int,
        max_completion_length: int,
        enable_thinking: bool,
    ) -> None:
        self.output_dir = output_dir
        self.metrics_path = output_dir / "metrics.jsonl"
        self.acc_stats = acc_stats
        self.tokenizer = tokenizer
        self.trace_items = trace_items
        self.trace_every = trace_every
        self.max_completion_length = max_completion_length
        self.enable_thinking = enable_thinking
        self._last_log_t = time.time()
        self._last_step = 0

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        now = time.time()
        dt = now - self._last_log_t
        dsteps = max(1, state.global_step - self._last_step)
        self._last_log_t = now
        self._last_step = state.global_step

        extra = self.acc_stats.pop_summary()
        logs.update(extra)
        logs["sec_per_step"] = round(dt / dsteps, 3)
        if torch.cuda.is_available():
            logs["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / (1024**2), 1)

        rec = {"step": state.global_step, "time": round(now, 2), **logs}
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if model is None or not self.trace_items or self.trace_every <= 0:
            return
        step = state.global_step
        is_final = step >= state.max_steps
        if step == 0 or (step % self.trace_every != 0 and not is_final):
            return
        self._sample_traces(model, step)

    def _sample_traces(self, model: Any, step: int) -> None:
        was_training = model.training
        orig_cache = getattr(model.config, "use_cache", None)
        model.eval()
        if orig_cache is not None:
            model.config.use_cache = True

        prompts = [
            gr.format_gsm8k_prompt(self.tokenizer, item["question"], enable_thinking=self.enable_thinking)
            for item in self.trace_items
        ]
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(model.device)
        in_len = enc["input_ids"].shape[1]

        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=self.max_completion_length,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        completions = self.tokenizer.batch_decode(gen[:, in_len:], skip_special_tokens=True)
        golds = [item["gold"] for item in self.trace_items]
        accs = score_accuracy(completions, golds)
        fmts = score_format(completions)

        records = []
        for item, comp, acc, fmt in zip(self.trace_items, completions, accs, fmts):
            records.append(
                {
                    "idx": item.get("idx"),
                    "question": item["question"],
                    "gold": item["gold"],
                    "completion": comp,
                    "accuracy_reward": float(acc),
                    "format_reward": float(fmt),
                }
            )

        out_path = self.output_dir / f"traces_step_{step:05d}.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "step": step,
                    "n": len(records),
                    "acc_mean": round(sum(accs) / max(1, len(accs)), 4),
                    "fmt_mean": round(sum(fmts) / max(1, len(fmts)), 4),
                    "traces": records,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        print(
            f"[trace] step={step} n={len(records)} "
            f"acc={sum(accs)/max(1,len(accs)):.3f} fmt={sum(fmts)/max(1,len(fmts)):.3f} -> {out_path}",
            flush=True,
        )

        if orig_cache is not None:
            model.config.use_cache = orig_cache
        if was_training:
            model.train()


def load_trace_slice(eval_slice_path: Path, n_traces: int) -> list[dict[str, Any]]:
    if n_traces <= 0:
        return []
    if eval_slice_path.exists():
        data = json.loads(eval_slice_path.read_text(encoding="utf-8"))
        items = data.get("items", data) if isinstance(data, dict) else data
        if isinstance(items, list) and items and isinstance(items[0], dict) and "question" in items[0]:
            out = []
            for it in items[:n_traces]:
                raw = it.get("gold") or it.get("answer") or ""
                out.append({"idx": it.get("idx"), "question": it["question"], "gold": gr.extract_gold_answer(str(raw))})
            return out
        indices = data.get("indices", items) if isinstance(data, dict) else items
        if isinstance(indices, list) and indices and isinstance(indices[0], int):
            ds_test = load_dataset("openai/gsm8k", "main", split="test")
            return [
                {
                    "idx": int(i),
                    "question": ds_test[int(i)]["question"],
                    "gold": gr.extract_gold_answer(ds_test[int(i)]["answer"]),
                }
                for i in indices[:n_traces]
            ]

    ds_test = load_dataset("openai/gsm8k", "main", split="test")
    return [
        {"idx": i, "question": ds_test[i]["question"], "gold": gr.extract_gold_answer(ds_test[i]["answer"])}
        for i in range(min(n_traces, len(ds_test)))
    ]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="R4 GSM8K GRPO / RLVR trainer")
    p.add_argument("--model", type=str, required=True, help="Local path or HF model ID")
    p.add_argument("--output-dir", type=str, required=True, help="Output directory for checkpoints/logs")
    p.add_argument("--max-steps", type=int, default=30, help="Total optimizer steps")
    p.add_argument("--num-generations", type=int, default=4, help="Group size G per prompt")
    p.add_argument(
        "--per-device-batch-size",
        type=int,
        default=4,
        help="Completions per micro-batch (must be divisible by num-generations or gen-batch)",
    )
    p.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps")
    p.add_argument("--max-completion-length", type=int, default=512, help="Max new tokens per rollout")
    p.add_argument("--lr", type=float, default=5e-6, help="Learning rate")
    p.add_argument("--beta", type=float, default=0.04, help="KL penalty coefficient")
    p.add_argument("--loss-type", type=str, default="grpo", help="GRPO loss type (grpo, dr_grpo, bnpo)")
    p.add_argument("--temperature", type=float, default=0.7, help="Rollout sampling temperature")
    p.add_argument("--top-p", type=float, default=0.95, help="Rollout top-p")
    p.add_argument("--optim", type=str, default="adamw_torch_fused", help="Optimizer name")
    p.add_argument("--save-steps", type=int, default=20, help="Checkpoint interval")
    p.add_argument("--logging-steps", type=int, default=1, help="Logging interval")
    p.add_argument("--trace-every", type=int, default=20, help="Sample 8 fixed traces every N steps (0=off)")
    p.add_argument("--n-traces", type=int, default=8, help="Number of fixed trace questions")
    p.add_argument("--eval-slice", type=str, default="data/gsm8k_eval100.json", help="Eval slice for traces")
    p.add_argument("--max-train-samples", type=int, default=0, help="Optional cap on train split (0=all 7473)")
    p.add_argument("--resume", type=str, default="", help="'auto' or explicit checkpoint path")
    p.add_argument("--lora", action="store_true", help="Use LoRA instead of full-parameter fine-tuning")
    p.add_argument("--lora-r", type=int, default=32, help="LoRA rank when --lora is set")
    p.add_argument("--no-grad-ckpt", action="store_true", help="Disable gradient checkpointing")
    p.add_argument("--enable-thinking", action="store_true", help="Enable Qwen3 thinking mode (default False)")
    p.add_argument("--seed", type=int, default=3407, help="Random seed")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Sanity check before allocating GPU memory
    if score_accuracy(["Step 1.\n\\boxed{42}"], ["42"]) != [1.0] or score_format(["Step 1.\n\\boxed{42}"]) != [0.1]:
        raise RuntimeError("Reward sanity check failed")

    print(f"[init] model={args.model} out={out_dir} max_steps={args.max_steps} G={args.num_generations}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    raw_ds = load_dataset("openai/gsm8k", "main", split="train")
    if args.max_train_samples > 0:
        raw_ds = raw_ds.select(range(min(args.max_train_samples, len(raw_ds))))

    def prep_row(row: dict[str, Any]) -> dict[str, Any]:
        gold = gr.extract_gold_answer(row["answer"])
        return {
            "prompt": gr.format_gsm8k_prompt(tok, row["question"], enable_thinking=args.enable_thinking),
            "answer": gold,
            "gold": gold,
        }

    train_ds: Dataset = raw_ds.map(prep_row, remove_columns=raw_ds.column_names)
    print(f"[data] train_rows={len(train_ds)} sample_prompt_chars={len(train_ds[0]['prompt'])}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        use_kernels=False,
    )
    if not args.no_grad_ckpt:
        model.config.use_cache = False

    peft_config = None
    if args.lora:
        from peft import LoraConfig

        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        )
        print(f"[model] LoRA enabled: r={args.lora_r}", flush=True)
    else:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[model] Full-param bf16: {n_params/1e6:.2f}M params", flush=True)

    acc_stats = AccuracyOnlyStats(num_generations=args.num_generations)

    def accuracy_reward(completions: list[Any], answer: list[str], **kwargs: Any) -> list[float]:
        scores = score_accuracy(completions, answer)
        acc_stats.record(scores)
        return scores

    def format_reward(completions: list[Any], **kwargs: Any) -> list[float]:
        return score_format(completions)

    cfg_params = set(inspect.signature(GRPOConfig.__init__).parameters.keys())
    cfg_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir),
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": max(1, int(args.max_steps * 0.05)),
        "max_steps": args.max_steps,
        "per_device_train_batch_size": args.per_device_batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "num_generations": args.num_generations,
        "max_completion_length": args.max_completion_length,
        "beta": args.beta,
        "loss_type": args.loss_type,
        "mask_truncated_completions": True,
        "bf16": True,
        "activation_checkpointing" if "activation_checkpointing" in cfg_params else "gradient_checkpointing": not args.no_grad_ckpt,
        "optim": args.optim,
        "max_grad_norm": 1.0,
        "logging_steps": args.logging_steps,
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "save_total_limit": 3,
        "report_to": "none",
        "seed": args.seed,
        "generation_kwargs": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "do_sample": True,
        },
    }
    if "temperature" in cfg_params:
        cfg_kwargs["temperature"] = args.temperature
    if "top_p" in cfg_params:
        cfg_kwargs["top_p"] = args.top_p

    filtered_cfg = {k: v for k, v in cfg_kwargs.items() if k in cfg_params}
    grpo_cfg = GRPOConfig(**filtered_cfg)

    trace_items = load_trace_slice(Path(args.eval_slice), args.n_traces)
    cb = GRPOMetricsAndTraceCallback(
        output_dir=out_dir,
        acc_stats=acc_stats,
        tokenizer=tok,
        trace_items=trace_items,
        trace_every=args.trace_every,
        max_completion_length=args.max_completion_length,
        enable_thinking=args.enable_thinking,
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[accuracy_reward, format_reward],
        args=grpo_cfg,
        train_dataset=train_ds,
        processing_class=tok,
        peft_config=peft_config,
        callbacks=[cb],
    )

    resume_ckpt: str | None = None
    if args.resume == "auto":
        resume_ckpt = find_latest_checkpoint(out_dir)
        print(f"[resume] auto -> {resume_ckpt}", flush=True)
    elif args.resume:
        resume_ckpt = args.resume
        print(f"[resume] explicit -> {resume_ckpt}", flush=True)

    t0 = time.time()
    trainer.train(resume_from_checkpoint=resume_ckpt)
    elapsed = time.time() - t0

    final_dir = out_dir / "final"
    trainer.save_model(str(final_dir))
    tok.save_pretrained(str(final_dir))

    peak_mib = torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
    summary = {
        "model": args.model,
        "output_dir": str(out_dir),
        "max_steps": args.max_steps,
        "num_generations": args.num_generations,
        "per_device_batch_size": args.per_device_batch_size,
        "grad_accum": args.grad_accum,
        "lora": args.lora,
        "elapsed_s": round(elapsed, 2),
        "sec_per_step": round(elapsed / max(1, args.max_steps), 3),
        "peak_vram_mib": round(peak_mib, 1),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== GRPO RUN SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
