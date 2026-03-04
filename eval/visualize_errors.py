import argparse
import json
import sys
import os
from pathlib import Path
from typing import List, Dict, Any
import torch
from tqdm import tqdm

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Ensure repo root is importable
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.eval import predict_answer, RAW_TEACHER_MODEL_ID, RAW_STUDENT_MODEL_ID
from eval.utils import load_eval_splits, load_grpo_splits, load_sft_splits


def generate_html_report(results: List[Dict[str, Any]], output_path: str, model_name: str):
    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Evaluation Report: {model_name}</title>
        <style>
            body {{ font-family: sans-serif; margin: 20px; background-color: #f4f4f9; }}
            h1 {{ color: #333; }}
            .summary {{ background: white; padding: 15px; border-radius: 8px; margin-bottom: 20px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
            .question-card {{ background: white; padding: 20px; border-radius: 8px; margin-bottom: 20px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); border-left: 5px solid #ccc; }}
            .correct {{ border-left-color: #28a745; }}
            .incorrect {{ border-left-color: #dc3545; }}
            .meta {{ font-size: 0.9em; color: #666; margin-bottom: 10px; }}
            .question-text {{ font-size: 1.1em; font-weight: bold; margin-bottom: 15px; }}
            .options {{ display: grid; gap: 10px; }}
            .option {{ padding: 10px; border: 1px solid #eee; border-radius: 4px; }}
            .option.selected {{ background-color: #e2e6ea; border-color: #adb5bd; }}
            .option.gold {{ background-color: #d4edda; border-color: #c3e6cb; }}
            .option.selected.incorrect-choice {{ background-color: #f8d7da; border-color: #f5c6cb; }}
            .badge {{ display: inline-block; padding: 3px 7px; border-radius: 10px; font-size: 0.8em; color: white; margin-right: 5px; }}
            .badge-type {{ background-color: #007bff; }}
            .badge-variant {{ background-color: #6c757d; }}
            .nll-score {{ float: right; font-family: monospace; font-size: 0.9em; color: #555; }}
        </style>
    </head>
    <body>
        <h1>Evaluation Report: {model_name}</h1>

        <div class="summary">
            <h2>Summary</h2>
            <p>Total Questions: {len(results)}</p>
            <p>Accuracy: {sum(r['is_correct'] for r in results) / len(results):.2%}</p>
        </div>

        <div class="questions">
    """

    for res in results:
        status_class = "correct" if res["is_correct"] else "incorrect"

        html_content += f"""
            <div class="question-card {status_class}">
                <div class="meta">
                    <span class="badge badge-type">{res['type']}</span>
                    <span class="badge badge-variant">Variant: {res['variant_id']}</span>
                    <span>Index: {res['index']}</span>
                </div>
                <div class="question-text">{res['question']}</div>
                <div class="options">
        """

        for key, text in res["answers"].items():
            classes = ["option"]
            if key == res["gold_answer"]:
                classes.append("gold")
            if key == res["predicted_answer"]:
                classes.append("selected")
                if not res["is_correct"]:
                    classes.append("incorrect-choice")

            nll = res["nll_scores"].get(key, float('inf'))

            html_content += f"""
                    <div class="{' '.join(classes)}">
                        <strong>{key}:</strong> {text}
                        <span class="nll-score">NLL: {nll:.4f}</span>
                    </div>
            """

        html_content += """
                </div>
            </div>
        """

    html_content += """
        </div>
    </body>
    </html>
    """

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"Report saved to {output_path}")


def load_model_simple(model_path: str, base_type: str = "student", sft_adapter_path: str = None):
    if base_type == "student":
        base_model_id = RAW_STUDENT_MODEL_ID
    elif base_type == "teacher":
        base_model_id = RAW_TEACHER_MODEL_ID
    else:
        base_model_id = base_type

    print(f"Loading base model: {base_model_id}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device_map = "auto" if torch.cuda.is_available() else None
    # Load base model
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        trust_remote_code=True,
        device_map=device_map,
        load_in_8bit=True if torch.cuda.is_available() else False
    )

    # Apply SFT adapter if provided (precursor to the main model_path)
    if sft_adapter_path:
        print(f"Loading SFT adapter from {sft_adapter_path}")
        model = PeftModel.from_pretrained(model, sft_adapter_path)
        print("Merging SFT adapter...")
        model = model.merge_and_unload()

    # Check if model_path is an adapter
    if os.path.isdir(model_path) and os.path.exists(os.path.join(model_path, "adapter_config.json")):
        print(f"Loading adapter from {model_path}")
        model = PeftModel.from_pretrained(model, model_path)
    elif model_path != base_model_id:
        # Try loading as full model
        print(f"Path {model_path} does not look like an adapter (no adapter_config.json).")
        print("Attempting to load as full model...")
        del model
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            device_map=device_map,
            load_in_8bit=True if torch.cuda.is_available() else False
        )
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

    model.eval()
    return model, tokenizer


def evaluate_and_visualize(model_path: str, output_file: str, split: str = "eval_test",
                           base_type: str = "student", sft_adapter_path: str = None):
    print(f"Loading model from {model_path}...")
    model, tokenizer = load_model_simple(model_path, base_type, sft_adapter_path)

    print(f"Loading dataset split: {split}...")
    if split == "eval_test":
        dataset = load_eval_splits(seed=42)["test"]
    elif split == "grpo_train":
        dataset = load_grpo_splits(seed=42)["train"]
    elif split == "sft_train":
        dataset = load_sft_splits(seed=42)["train"]
    else:
        raise ValueError(f"Unknown split: {split}")

    results = []

    print("Running evaluation...")
    for example in tqdm(dataset):
        # Use predict_answer from eval.py
        pred_result = predict_answer(model, tokenizer, example)

        results.append({
            "index": example.get("index"),
            "type": example.get("type"),
            "variant_id": example.get("variant_id"),
            "question": example["question"],
            "answers": example["answers"],
            "gold_answer": example["gold_answer"],
            "predicted_answer": pred_result.predicted,
            "is_correct": pred_result.correct,
            "nll_scores": pred_result.nll_scores
        })

    generate_html_report(results, output_file, model_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize model errors on MCQ dataset.")
    parser.add_argument("model_path", type=str, help="Path to the model or adapter.")
    parser.add_argument("--output", type=str, default="eval_report.html", help="Output HTML file path.")
    parser.add_argument("--split", type=str, default="eval_test", choices=["eval_test", "grpo_train", "sft_train"],
                        help="Dataset split to evaluate.")
    parser.add_argument("--base", type=str, default="student", choices=["student", "teacher"],
                        help="Base model type: 'student' or 'teacher'")
    parser.add_argument("--sft-adapter", type=str, default=None,
                        help="Path to SFT LoRA adapter directory (to be merged before loading model_path).")

    args = parser.parse_args()

    evaluate_and_visualize(args.model_path, args.output, args.split, args.base, args.sft_adapter)
