#!/usr/bin/env python3
"""Strict GSM8K answer extraction, normalization, and dual GRPO reward functions."""

from __future__ import annotations

import argparse
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Iterable, List, Optional, Sequence

SYSTEM_PROMPT = (
    "Solve the math problem step by step. "
    "Put your final numerical answer inside \\boxed{}."
)

_FRAC_RE = re.compile(r"^\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}$")
_HASH_RE = re.compile(r"####\s*([^\n]+)")
_LAST_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?")


def format_gsm8k_prompt(tokenizer, question: str, enable_thinking: bool = False) -> str:
    """Render a GSM8K question into a plain prompt string using the model's chat template."""
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question.strip()},
    ]
    if getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
    return f"System: {SYSTEM_PROMPT}\nUser: {question.strip()}\nAssistant:\n"


def extract_all_boxed(text: str) -> List[str]:
    """Extract all balanced \\boxed{...} spans (supports nested braces like \\frac{1}{2})."""
    results: List[str] = []
    marker = "\\boxed{"
    idx = 0
    n = len(text)
    while idx < n:
        pos = text.find(marker, idx)
        if pos == -1:
            break
        start = pos + len(marker)
        depth = 1
        i = start
        while i < n and depth > 0:
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        if depth == 0:
            results.append(text[start : i - 1].strip())
            idx = i
        else:
            break
    return results


def normalize_number(raw: Optional[str]) -> Optional[Fraction]:
    """Normalize a numeric string (commas, $, %, units, decimals, fractions) to exact Fraction."""
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    # Strip outer math delimiters / spaces
    s = s.strip("$").strip()
    s = s.replace("\\,", "").replace("\\ ", "").replace(",", "").strip()
    if s.endswith("."):
        s = s[:-1].strip()

    # Handle LaTeX \frac{a}{b}
    m = _FRAC_RE.match(s)
    if m:
        num = normalize_number(m.group(1))
        den = normalize_number(m.group(2))
        if num is not None and den is not None and den != 0:
            return num / den
        return None

    # Strip leading currency symbols and trailing % or simple unit words
    s = re.sub(r"^(?:USD|\$|€|£)\s*", "", s)
    s = re.sub(r"\s*(?:%|[a-zA-Z]+(?:\s+[a-zA-Z]+)?)\s*$", "", s).strip()
    if not s:
        return None

    # Handle plain a/b fraction
    if "/" in s and s.count("/") == 1:
        a, b = s.split("/", 1)
        try:
            fa, fb = Decimal(a.strip()), Decimal(b.strip())
            if fb == 0:
                return None
            return Fraction(fa) / Fraction(fb)
        except InvalidOperation:
            return None

    try:
        return Fraction(Decimal(s))
    except InvalidOperation:
        return None


def extract_gold_answer(answer_field: str) -> str:
    """Extract the gold answer string after #### from GSM8K's answer field."""
    matches = _HASH_RE.findall(answer_field)
    if not matches:
        raise ValueError(f"Could not find '####' in gold answer: {answer_field[:80]!r}")
    return matches[-1].strip()


def extract_strict_answer(text: str) -> Optional[str]:
    """Priority 1: last \\boxed{...}; Priority 2: last #### <num>. No fallback."""
    boxed = extract_all_boxed(text)
    if boxed:
        return boxed[-1]
    hashes = _HASH_RE.findall(text)
    if hashes:
        return hashes[-1].strip()
    return None


def extract_last_number_diagnostic(text: str) -> Optional[str]:
    """Diagnostic-only fallback: last numeric token in text (NEVER rewarded)."""
    matches = _LAST_NUM_RE.findall(text)
    return matches[-1] if matches else None


def is_correct(pred_raw: Optional[str], gold_raw: str) -> bool:
    pred_val = normalize_number(pred_raw)
    gold_val = normalize_number(gold_raw)
    if pred_val is None or gold_val is None:
        return False
    return pred_val == gold_val


def completion_to_text(comp) -> str:
    """Support both plain string completions and TRL conversational list-of-dicts."""
    if isinstance(comp, str):
        return comp
    if isinstance(comp, list) and comp and isinstance(comp[-1], dict):
        return str(comp[-1].get("content", ""))
    return str(comp)


class AccuracyGroupTracker:
    """Tracks accuracy-only zero-variance group fraction across GRPO steps."""

    def __init__(self, num_generations: int):
        self.num_generations = max(1, int(num_generations))
        self.last_acc_zero_std_frac: float = 0.0
        self.last_acc_mean: float = 0.0
        self.last_all_zero_frac: float = 0.0
        self.last_all_one_frac: float = 0.0

    def update(self, acc_rewards: Sequence[float]) -> None:
        g = self.num_generations
        n = len(acc_rewards)
        if n == 0:
            return
        self.last_acc_mean = sum(acc_rewards) / n
        if n < g or n % g != 0:
            return
        n_groups = n // g
        zero_std = 0
        all_zero = 0
        all_one = 0
        for i in range(n_groups):
            grp = acc_rewards[i * g : (i + 1) * g]
            if max(grp) == min(grp):
                zero_std += 1
                if grp[0] == 0.0:
                    all_zero += 1
                elif grp[0] == 1.0:
                    all_one += 1
        self.last_acc_zero_std_frac = zero_std / n_groups
        self.last_all_zero_frac = all_zero / n_groups
        self.last_all_one_frac = all_one / n_groups


def make_reward_funcs(num_generations: int):
    """Return (accuracy_reward, format_reward, tracker) for TRL GRPOTrainer."""
    tracker = AccuracyGroupTracker(num_generations=num_generations)

    def accuracy_reward(completions, gold_answer, **kwargs) -> List[float]:
        scores: List[float] = []
        for comp, gold in zip(completions, gold_answer):
            text = completion_to_text(comp)
            pred = extract_strict_answer(text)
            scores.append(1.0 if is_correct(pred, gold) else 0.0)
        tracker.update(scores)
        return scores

    def format_reward(completions, **kwargs) -> List[float]:
        scores: List[float] = []
        for comp in completions:
            text = completion_to_text(comp)
            boxed = extract_all_boxed(text)
            ok = len(boxed) == 1 and normalize_number(boxed[0]) is not None
            scores.append(0.1 if ok else 0.0)
        return scores

    return accuracy_reward, format_reward, tracker


def _run_self_test() -> None:
    acc_fn, fmt_fn, tracker = make_reward_funcs(num_generations=4)

    # 1. Extraction & normalization edge cases
    cases = [
        ("So the answer is \\boxed{1,234.00}.", "1234", 1.0, 0.1),
        ("Result: \\boxed{\\frac{1}{2}}", "0.5", 1.0, 0.1),
        ("Result: \\boxed{$42 dollars}", "42", 1.0, 0.1),
        ("First \\boxed{10}, actually \\boxed{42}", "42", 1.0, 0.0),  # multiple boxed -> format 0.0
        ("Work...\n#### -15.5", "-31/2", 1.0, 0.0),  # #### gives accuracy, no boxed -> format 0.0
        ("The answer is 42.", "42", 0.0, 0.0),  # unboxed -> strict accuracy 0.0
        ("Empty \\boxed{} or \\boxed{abc}", "42", 0.0, 0.0),
        ("Unclosed \\boxed{42", "42", 0.0, 0.0),
    ]
    for text, gold, exp_acc, exp_fmt in cases:
        a = acc_fn([text], [gold])[0]
        f = fmt_fn([text])[0]
        assert a == exp_acc, f"acc mismatch for {text!r}: got {a}, expected {exp_acc}"
        assert f == exp_fmt, f"fmt mismatch for {text!r}: got {f}, expected {exp_fmt}"

    # 2. Group zero-std tracker test (group 1: all 0; group 2: mixed -> zero_std_frac = 0.5)
    comps = ["bad", "bad", "bad", "bad", "\\boxed{5}", "bad", "\\boxed{5}", "bad"]
    golds = ["5"] * 8
    acc_fn(comps, golds)
    assert abs(tracker.last_acc_zero_std_frac - 0.5) < 1e-9
    assert abs(tracker.last_all_zero_frac - 0.5) < 1e-9
    assert abs(tracker.last_all_one_frac - 0.0) < 1e-9
    print("[self-test] All 8 extraction/normalization cases + group tracker PASSED.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        _run_self_test()
