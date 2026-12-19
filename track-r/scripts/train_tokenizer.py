import argparse
import time
from pathlib import Path
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from transformers import AutoTokenizer, PreTrainedTokenizerFast

CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)

SPECIAL_TOKENS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]


def doc_iterator(dataset_name: str, subset: str, num_docs: int, batch_size: int = 1000):
    ds = load_dataset(dataset_name, name=subset, split="train", streaming=True)
    batch = []
    seen = 0
    t0 = time.time()
    for row in ds:
        text = row.get("text", "")
        if not text:
            continue
        batch.append(text)
        seen += 1
        if len(batch) >= batch_size:
            yield batch
            batch = []
        if seen % 25000 == 0:
            elapsed = time.time() - t0
            print(f"[tokenizer] streamed {seen:,}/{num_docs:,} docs ({elapsed:.1f}s)", flush=True)
        if seen >= num_docs:
            break
    if batch:
        yield batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--subset", default="sample-10BT")
    parser.add_argument("--num-docs", type=int, default=200_000)
    parser.add_argument("--vocab-size", type=int, default=32_768)
    parser.add_argument("--output-dir", default="tokenizer")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    t0 = time.time()
    tok.train_from_iterator(
        doc_iterator(args.dataset, args.subset, args.num_docs),
        trainer=trainer,
        length=args.num_docs,
    )
    print(f"[tokenizer] BPE training finished in {time.time() - t0:.1f}s")

    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>", "<|im_end|>"],
        model_max_length=2048,
        clean_up_tokenization_spaces=False,
        chat_template=CHAT_TEMPLATE,
    )
    hf_tok.save_pretrained(out_dir)

    # Verification reload
    reloaded = AutoTokenizer.from_pretrained(out_dir)
    print(f"Saved to: {out_dir.resolve()} | vocab_size={len(reloaded)}")
    for st in SPECIAL_TOKENS:
        tid = reloaded.convert_tokens_to_ids(st)
        enc = reloaded.encode(st, add_special_tokens=False)
        print(f"  special {st:14s} -> id={tid}, encode={enc}")
        assert enc == [tid], f"Special token {st} split into {enc}"

    sample = "The capital of France is Paris. 17 * 24 = 408.\nprint('hello')\n"
    roundtrip = reloaded.decode(reloaded.encode(sample, add_special_tokens=False))
    assert roundtrip == sample, f"Roundtrip mismatch: {roundtrip!r}"
    print("Roundtrip ASCII/code check: OK")

    msgs = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is 17 * 24?"},
    ]
    rendered = reloaded.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    print("Chat template preview:\n" + rendered)
    assert "<|im_start|>assistant\n" in rendered


if __name__ == "__main__":
    import os, sys
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
