#!/usr/bin/env python3
"""
Merge a PEFT LoRA adapter into a base model and save a standalone full model.

Usage:
  python -m grpo.merge_adapter \
    --base-model Qwen/Qwen2.5-7B-Instruct \
    --adapter-dir grpo/output/20251128_185655/output/final \
    --out-dir grpo/output/20251128_185655/merged_full_model

Notes:
- This loads the base model and adapter, merges via PEFT, then saves a full model
  that can be evaluated by eval/eval.py which expects full (non-adapter) models.
- Tokenizer is saved from the adapter dir if present, otherwise from the base model.
"""
import argparse
import os
import sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from peft import PeftModel
except ImportError:
    print("Error: peft is required. pip install peft")
    sys.exit(1)


def parse_args():
    p = argparse.ArgumentParser(description="Merge a LoRA adapter into a base model")
    p.add_argument("--base-model", required=True, help="HF model id or local path to base model")
    p.add_argument("--adapter-dir", required=True, help="Path to LoRA adapter directory (contains adapter_config.json)")
    p.add_argument("--out-dir", required=True, help="Directory to save merged full model")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Device to use for merging")
    p.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"], help="Torch dtype for loading")
    return p.parse_args()


def resolve_dtype(arg: str):
    if arg == "auto":
        return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    return {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[arg]


def main():
    args = parse_args()

    device_map = "auto" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else None
    dtype = resolve_dtype(args.dtype)

    print(f"Loading base model: {args.base_model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        device_map=device_map,
        torch_dtype=dtype,
        trust_remote_code=True,
    )

    print(f"Loading adapter from: {args.adapter_dir}")
    model = PeftModel.from_pretrained(model, args.adapter_dir)

    print("Merging adapter into base model (this may take a while)…")
    model = model.merge_and_unload()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save model
    print(f"Saving merged model to: {out_dir}")
    model.save_pretrained(out_dir)

    # Save tokenizer (prefer adapter dir if it has tokenizer files; else base)
    tok_src = args.adapter_dir if (Path(args.adapter_dir) / "tokenizer_config.json").exists() else args.base_model
    print(f"Saving tokenizer from: {tok_src}")
    tok = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.save_pretrained(out_dir)

    print("Done. You can now evaluate using eval/eval.py with the merged model path.")


if __name__ == "__main__":
    main()
