import argparse
import json
import time
from pathlib import Path
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer


def flush_array(path: Path, arr: np.ndarray):
    tmp = path.with_suffix(path.suffix + ".tmp")
    arr.tofile(tmp)
    tmp.replace(path)


def save_json(path: Path, obj: dict):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer-dir", default="tokenizer")
    parser.add_argument("--output-dir", default="data/pretrain_smoke")
    parser.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--subset", default="sample-10BT")
    parser.add_argument("--skip-docs", type=int, default=200_000)
    parser.add_argument("--val-tokens", type=int, default=2_000_000)
    parser.add_argument("--train-tokens", type=int, default=25_000_000)
    parser.add_argument("--shard-tokens", type=int, default=25_000_000)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "state.json"
    meta_path = out_dir / "meta.json"

    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    tok.model_max_length = 1_000_000
    assert len(tok) <= 65535, "vocab_size exceeds uint16 range"
    eos_id = tok.eos_token_id

    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        print(f"[resume] Loaded state: {state}")
    else:
        state = {
            "docs_skipped": 0,
            "docs_processed": 0,
            "val_done": False,
            "val_tokens": 0,
            "train_shards": [],
            "train_tokens": 0,
        }

    if state["val_done"] and state["train_tokens"] >= args.train_tokens:
        print("[done] Target val & train tokens already complete. Nothing to do.")
        return

    ds = load_dataset(args.dataset, name=args.subset, split="train", streaming=True)
    total_skip = args.skip_docs + state["docs_processed"]
    if total_skip > 0:
        print(f"[stream] Skipping {total_skip:,} docs (tokenizer overlap + already processed)...")
        ds = ds.skip(total_skip)

    buf = []
    batch_texts = []
    t0 = time.time()

    def process_batch(texts):
        nonlocal buf
        encoded = tok(texts, add_special_tokens=False)["input_ids"]
        for ids in encoded:
            if ids:
                buf.extend(ids)
                buf.append(eos_id)
        state["docs_processed"] += len(texts)

    def try_write_shards():
        nonlocal buf
        # 1. Write val.bin first (strictly disjoint)
        if not state["val_done"] and len(buf) >= args.val_tokens:
            val_arr = np.array(buf[: args.val_tokens], dtype=np.uint16)
            flush_array(out_dir / "val.bin", val_arr)
            buf = buf[args.val_tokens :]
            state["val_done"] = True
            state["val_tokens"] = args.val_tokens
            save_json(state_path, state)
            print(f"[val] Wrote val.bin ({args.val_tokens:,} tokens, {time.time()-t0:.1f}s)", flush=True)

        # 2. Write train shards
        while state["val_done"] and state["train_tokens"] < args.train_tokens:
            remaining = args.train_tokens - state["train_tokens"]
            need = min(args.shard_tokens, remaining)
            if len(buf) < need:
                break
            shard_idx = len(state["train_shards"])
            shard_name = f"train_{shard_idx:04d}.bin"
            arr = np.array(buf[:need], dtype=np.uint16)
            flush_array(out_dir / shard_name, arr)
            buf = buf[need:]
            state["train_shards"].append({"file": shard_name, "tokens": need})
            state["train_tokens"] += need
            save_json(state_path, state)
            print(
                f"[train] Wrote {shard_name} ({need:,} tokens) | "
                f"total={state['train_tokens']:,}/{args.train_tokens:,} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    for row in ds:
        text = row.get("text", "")
        if text:
            batch_texts.append(text)
        if len(batch_texts) >= args.batch_size:
            process_batch(batch_texts)
            batch_texts = []
            try_write_shards()
            if state["val_done"] and state["train_tokens"] >= args.train_tokens:
                break

    if batch_texts and not (state["val_done"] and state["train_tokens"] >= args.train_tokens):
        process_batch(batch_texts)
        try_write_shards()

    meta = {
        "dtype": "uint16",
        "vocab_size": len(tok),
        "eos_token_id": eos_id,
        "val_file": "val.bin",
        "val_tokens": state["val_tokens"],
        "train_shards": state["train_shards"],
        "total_train_tokens": state["train_tokens"],
    }
    save_json(meta_path, meta)
    print(f"[complete] Meta saved to {meta_path} | val={meta['val_tokens']:,} | train={meta['total_train_tokens']:,}")


if __name__ == "__main__":
    import os, sys
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
