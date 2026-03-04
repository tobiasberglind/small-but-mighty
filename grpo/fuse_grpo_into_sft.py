#!/usr/bin/env python3
"""
Fuse (merge) a GRPO LoRA adapter into an already SFT-merged full model to produce
final full weights containing both SFT and GRPO improvements.

Usage example:
  python -m grpo.fuse_grpo_into_sft \
    --sft-full-model grpo/output/20251128_185655/sft_merged_full_model \
    --grpo-adapter grpo/output/20251128_185655/output/final \
    --out-dir grpo/output/20251128_185655/fused_sft_grpo_full_model

After fusion, evaluate:
  python eval/eval.py \
    --models "SFT=grpo/output/20251128_185655/sft_merged_full_model" "SFT_GRPO=grpo/output/20251128_185655/fused_sft_grpo_full_model" \
    --dataset dataset/eval/eval_synthetic.jsonl --device cuda
"""
import argparse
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
    p = argparse.ArgumentParser(description="Fuse GRPO adapter into SFT full model")
    p.add_argument("--sft-full-model", required=True,
                   help="Path to full SFT merged model (directory with model.safetensors or shard files)")
    p.add_argument("--grpo-adapter", required=True,
                   help="Path to GRPO LoRA adapter directory (adapter_config.json present)")
    p.add_argument("--out-dir", required=True, help="Output directory for fused full model")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Device for merge")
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

    sft_path = Path(args.sft_full_model)
    grpo_path = Path(args.grpo_adapter)
    if not sft_path.is_dir():
        print(f"Error: SFT full model directory not found: {sft_path}")
        sys.exit(1)
    if not (grpo_path / "adapter_config.json").exists():
        print(f"Error: GRPO adapter_config.json not found in {grpo_path}")
        sys.exit(1)

    print(f"Loading SFT full model: {sft_path}")
    model = AutoModelForCausalLM.from_pretrained(
        str(sft_path),
        device_map=device_map,
        torch_dtype=dtype,
        trust_remote_code=True,
    )

    print(f"Attaching GRPO adapter: {grpo_path}")
    model = PeftModel.from_pretrained(model, str(grpo_path))

    print("Merging GRPO adapter into SFT weights…")
    model = model.merge_and_unload()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Saving fused model to: {out_dir}")
    model.save_pretrained(out_dir)

    # Save tokenizer (prefer GRPO adapter tokenizer if present for consistency)
    tok_src = grpo_path if (grpo_path / "tokenizer_config.json").exists() else sft_path
    print(f"Saving tokenizer from: {tok_src}")
    tok = AutoTokenizer.from_pretrained(str(tok_src), trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.save_pretrained(out_dir)

    print("Fusion complete.")
    print("Evaluate with: eval/eval.py --models \"SFT={sft_path}\" \"SFT_GRPO={out_dir}\" --dataset dataset/eval/eval_synthetic.jsonl --device cuda")


if __name__ == "__main__":
    main()
