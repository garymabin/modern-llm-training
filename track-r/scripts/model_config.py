import argparse
import json
import math
from pathlib import Path
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM


def load_config(path: str) -> Qwen3Config:
    with open(path, "r", encoding="utf-8") as f:
        cfg_dict = json.load(f)
    return Qwen3Config(**cfg_dict)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/model_108m.json")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=1024)
    args = parser.parse_args()

    cfg = load_config(args.config)
    torch.manual_seed(42)
    model = Qwen3ForCausalLM(cfg)

    total_params = sum(p.numel() for p in model.parameters())
    embed_params = model.model.embed_tokens.weight.numel()
    non_embed_params = total_params - embed_params

    print(f"Config: {Path(args.config).name}")
    print(f"Total params (unique, tied): {total_params:,} ({total_params / 1e6:.2f}M)")
    print(f"  Embedding params:          {embed_params:,} ({embed_params / 1e6:.2f}M)")
    print(f"  Non-embedding params:      {non_embed_params:,} ({non_embed_params / 1e6:.2f}M)")
    assert 105_000_000 <= total_params <= 115_000_000, f"Out of 105M-115M target: {total_params}"

    # Verify bf16 forward + backward on GPU
    device = "cuda"
    model = model.to(device=device, dtype=torch.bfloat16)
    torch.cuda.reset_peak_memory_stats()

    input_ids = torch.randint(0, cfg.vocab_size, (args.batch_size, args.seq_len), device=device)
    out = model(input_ids=input_ids, labels=input_ids)
    loss = out.loss
    loss.backward()
    torch.cuda.synchronize()

    grad_ok = all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )
    peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    expected_loss = math.log(cfg.vocab_size)

    print(f"Forward/backward OK | batch={args.batch_size} seq={args.seq_len}")
    print(f"Init loss: {loss.item():.4f} (expected ~ln({cfg.vocab_size})={expected_loss:.4f})")
    print(f"All grads finite: {grad_ok} | Peak VRAM allocated: {peak_mib:.1f} MiB")
    assert grad_ok, "Found NaN/Inf gradients!"


if __name__ == "__main__":
    main()
