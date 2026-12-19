import argparse
import json
from pathlib import Path
import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="runs/dpo_smoke/final")
    parser.add_argument("--probes", default="probes.json")
    parser.add_argument("--output", default="runs/dpo_smoke/probes_out.json")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()

    device = "cuda"
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = Qwen3ForCausalLM.from_pretrained(
        args.model_dir, torch_dtype=torch.bfloat16, use_kernels=False
    ).to(device)
    model.eval()

    probes = json.loads(Path(args.probes).read_text(encoding="utf-8"))
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_ids = [tok.eos_token_id] + ([im_end_id] if isinstance(im_end_id, int) and im_end_id >= 0 else [])

    results = []
    for p in probes:
        if p["mode"] == "chat":
            text = tok.apply_chat_template(
                [{"role": "user", "content": p["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            text = p["prompt"]

        inputs = tok(text, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                eos_token_id=eos_ids,
                pad_token_id=tok.pad_token_id,
            )
        gen_ids = out[0][inputs["input_ids"].shape[1] :]
        resp = tok.decode(gen_ids, skip_special_tokens=True)
        results.append(
            {
                "id": p["id"],
                "category": p["category"],
                "mode": p["mode"],
                "prompt": p["prompt"],
                "response": resp,
                "output_tokens": int(len(gen_ids)),
                "char_len": len(resp),
            }
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[probes] Saved {len(results)} probe outputs to {out_path}")
    for r in results[:3]:
        print(f"  [{r['id']}] {r['prompt']!r} -> {r['response'][:80]!r} ({r['output_tokens']} tok)")


if __name__ == "__main__":
    main()
