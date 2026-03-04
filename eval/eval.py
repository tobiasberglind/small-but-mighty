#!/usr/bin/env python3
"""
Compare multiple model variants on the MCQ dataset using NLL-based answer ranking.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

# Ensure repo root is importable
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.utils import load_eval_splits, load_grpo_splits, load_sft_splits
from raw_finetuning.config import SYSTEM_PROMPT

MODEL_MAP = {
    "0.5B": "Qwen/Qwen2.5-0.5B-Instruct",
    "1.5B": "Qwen/Qwen2.5-1.5B-Instruct",
    "7B": "Qwen/Qwen2.5-7B-Instruct",
}
RAW_TEACHER_MODEL_ID = MODEL_MAP["7B"]
RAW_STUDENT_MODEL_ID = MODEL_MAP["1.5B"]
SEED = 42


@dataclass
class PredictionResult:
    """Result of a single MCQ prediction with all NLL scores."""

    question: str  # Keep for wandb logging to understand errors
    gold: str  # e.g., "A", "B", "C", "D", "E"
    predicted: str  # e.g., "A", "B", "C", "D", "E"
    nll_scores: Dict[str, float]  # e.g., {"A": 1.23, "B": 4.56, ...}
    correct: bool
    example_type: str  # "original" or "ood"


# ----------------------------------------------------------------------
# Argument parsing
# ----------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate models via NLL ranking on MCQ data."
    )
    parser.add_argument(
        "--base",
        type=str,
        required=True,
        help="Base model type: 'student', 'teacher', or a specific size (0.5B, 1.5B, 7B)",
    )
    parser.add_argument(
        "--sft-adapter",
        type=str,
        default=None,
        help="Path to SFT LoRA adapter directory (contains adapter_config.json).",
    )
    parser.add_argument(
        "--grpo-adapter",
        type=str,
        default=None,
        help="Path to GRPO LoRA adapter directory (contains adapter_config.json).",
    )
    parser.add_argument(
        "--kd-adapter",
        type=str,
        default=None,
        help="Path to KD LoRA adapter directory (contains adapter_config.json). Only valid for student base.",
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Enable Weights & Biases logging.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug output for tokenization and NLL calculation.",
    )
    args = parser.parse_args()

    # Validate: KD adapter only allowed with student base
    if args.kd_adapter and args.base != "student":
        parser.error("--kd-adapter can only be used with --base student")

    # Validate: GRPO adapter only allowed with teacher base
    if args.grpo_adapter and args.base != "teacher":
        parser.error("--grpo-adapter can only be used with --base teacher")

    return args


# ----------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_tokenizer_ready(tokenizer) -> None:
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token is None:
        raise ValueError("Tokenizer lacks both pad_token and eos_token.")


# ----------------------------------------------------------------------
# Model loader
# ----------------------------------------------------------------------
def load_model_with_adapters(
    base_type: str,
    sft_path: str | None = None,
    grpo_path: str | None = None,
    kd_path: str | None = None,
) -> Tuple[object, object]:
    """
    Load base model and sequentially apply LoRA adapters.

    Args:
        base_type: "student" or "teacher"
        sft_path: Optional path to SFT LoRA adapter
        grpo_path: Optional path to GRPO LoRA adapter
        kd_path: Optional path to KD LoRA adapter (student only)

    Returns:
        Tuple of (model, tokenizer)
    """

    def resolve_adapter_path(path: str | None) -> str | None:
        if path is None:
            return None

        # Try relative to CWD first, then relative to REPO_ROOT
        search_paths = [Path(path)]
        if not Path(path).is_absolute():
            search_paths.append(REPO_ROOT / path)

        for p in search_paths:
            if (p / "adapter_config.json").exists():
                return str(p)
            if (p / "final" / "adapter_config.json").exists():
                print(f"Discovered adapter in 'final' subdirectory at {p}")
                return str(p / "final")

        return str(path)

    sft_path = resolve_adapter_path(sft_path)
    grpo_path = resolve_adapter_path(grpo_path)
    kd_path = resolve_adapter_path(kd_path)

    # Determine base model ID
    if base_type in MODEL_MAP:
        base_model_id = MODEL_MAP[base_type]
    elif base_type == "student":
        base_model_id = RAW_STUDENT_MODEL_ID
    elif base_type == "teacher":
        base_model_id = RAW_TEACHER_MODEL_ID
    else:
        # Check if it's already a model ID
        base_model_id = base_type

    print(f"Loading base model: {base_model_id}")

    # Load tokenizer from base model
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    ensure_tokenizer_ready(tokenizer)

    # Load base model
    device_cfg = (
        dict(load_in_8bit=True, device_map="auto") if torch.cuda.is_available() else {}
    )
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id, trust_remote_code=True, **device_cfg
    )

    # Sequentially apply adapters, merging each before applying the next
    # (This matches how GRPO/KD were trained on merged SFT weights)
    if sft_path:
        model = PeftModel.from_pretrained(model, sft_path)
        if grpo_path or kd_path:
            model = model.merge_and_unload()

    if grpo_path:
        model = PeftModel.from_pretrained(model, grpo_path)
        if kd_path:
            model = model.merge_and_unload()

    if kd_path:
        model = PeftModel.from_pretrained(model, kd_path)

    model.eval()
    return model, tokenizer


# ----------------------------------------------------------------------
# Prompt construction
# ----------------------------------------------------------------------
def build_context_ids(tokenizer, question: str, debug: bool = False) -> List[int]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    # We DO want the generation prompt because model was trained this way
    # `apply_chat_template` returns a dict when `tokenize=True, return_dict=True`
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
    )

    if debug:
        print("\n" + "=" * 60)
        print("DEBUG: CHAT TEMPLATE")
        print("=" * 60)
        print(
            f"Question: {question[:100]}..."
            if len(question) > 100
            else f"Question: {question}"
        )
        print(f"Context tokens: {len(prompt['input_ids'])}")
        print(f"Context decoded:\n{tokenizer.decode(prompt['input_ids'])}")
        print(f"Context ends with: {repr(tokenizer.decode(prompt['input_ids'][-10:]))}")
        print("=" * 60)

    return prompt["input_ids"]


# ----------------------------------------------------------------------
# **Correct token-level mean NLL scoring**
# ----------------------------------------------------------------------
def answer_nll_mean(
    model, tokenizer, context_ids: List[int], answer_text: str, debug: bool = False
) -> float:
    """
    Returns -log p(answer_text | context) using mean token logprobs,
    masking out the context prefix.
    """

    ans_ids = tokenizer(answer_text, add_special_tokens=False)["input_ids"]
    if not ans_ids:
        raise ValueError("Empty tokenization for answer option.")

    full_ids = context_ids + ans_ids
    full = torch.tensor([full_ids], device=next(model.parameters()).device)

    # shift for autoregressive prediction
    input_ids = full[:, :-1]
    target_ids = full[:, 1:]

    with torch.no_grad():
        logits = model(input_ids).logits  # [1, seq_len-1, vocab]
        logprobs = torch.log_softmax(logits, dim=-1)

    # Get logprob of each actual next token
    tgt_logprobs = logprobs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)

    # Mask out prefix
    context_len = len(context_ids)
    start = context_len - 1  # answer tokens start predicting at this index
    ans_logprobs = tgt_logprobs[:, start:]

    if debug:
        print("\n" + "-" * 60)
        print("DEBUG: NLL CALCULATION")
        print("-" * 60)
        print(
            f"Answer text: {repr(answer_text[:80])}..."
            if len(answer_text) > 80
            else f"Answer text: {repr(answer_text)}"
        )
        print(f"Answer tokens ({len(ans_ids)}): {ans_ids}")
        print(f"Answer decoded: {repr(tokenizer.decode(ans_ids))}")
        print(f"Context length: {context_len}")
        print(f"Full sequence length: {len(full_ids)}")
        print("-" * 40)
        print(f"Scoring positions: {start} to {tgt_logprobs.shape[1] - 1}")
        print(
            f"Number of positions scored: {ans_logprobs.shape[1]} (should equal {len(ans_ids)})"
        )
        scored_target_ids = target_ids[0, start:].tolist()
        print(f"Target tokens being scored: {scored_target_ids}")
        print(f"Decoded targets: {repr(tokenizer.decode(scored_target_ids))}")
        assert ans_logprobs.shape[1] == len(ans_ids), (
            f"Mismatch! Scoring {ans_logprobs.shape[1]} positions but answer has {len(ans_ids)} tokens"
        )
        print("-" * 60)

    # Mean logprobs → length-normalized log p(answer | context)
    total_logprob = ans_logprobs.mean().item()

    # Return NLL
    return -total_logprob


def predict_answer(
    model, tokenizer, example: dict, debug: bool = False
) -> PredictionResult:
    """Predict answer and return full result with all NLL scores."""
    question = example["question"]
    answers = example["answers"]
    gold = example["gold_answer"]
    example_type = example.get("type", "unknown")
    context_ids = build_context_ids(tokenizer, question, debug=debug)

    nll_scores = {}
    best_key = None
    best_nll = float("inf")

    for key, answer_text in answers.items():
        nll = answer_nll_mean(model, tokenizer, context_ids, answer_text, debug=debug)
        nll_scores[key] = round(nll, 3)
        if nll < best_nll:
            best_nll = nll
            best_key = key

    if best_key is None:
        raise RuntimeError("Could not choose an answer.")

    return PredictionResult(
        question=question,
        gold=gold,
        predicted=best_key,
        nll_scores=nll_scores,
        correct=(best_key == gold),
        example_type=example_type,
    )


# ----------------------------------------------------------------------
# Split evaluation
# ----------------------------------------------------------------------
def evaluate_split(
    model, tokenizer, dataset, debug: bool = False
) -> Tuple[Dict[str, float], List[PredictionResult]]:
    """Evaluate model on a dataset split. Returns metrics and all predictions."""
    predictions: List[PredictionResult] = []
    type_totals = {"original": 0, "ood": 0}
    type_correct = {"original": 0, "ood": 0}

    for ex in tqdm(dataset, desc="Examples", leave=False):
        result = predict_answer(model, tokenizer, ex, debug=debug)
        predictions.append(result)

        if result.example_type in type_totals:
            type_totals[result.example_type] += 1
            type_correct[result.example_type] += result.correct

    total = len(predictions)
    correct = sum(p.correct for p in predictions)
    metrics = {"all": correct / total if total else float("nan")}

    for t in type_totals:
        metrics[t] = (
            type_correct[t] / type_totals[t] if type_totals[t] else float("nan")
        )

    return metrics, predictions


# ----------------------------------------------------------------------
# Evaluate model across splits
# ----------------------------------------------------------------------
SPLIT_NAMES = ["sft_train", "grpo_train", "eval_test"]


def evaluate_model_across_splits(
    label: str, loader, datasets, debug: bool = False
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, List[PredictionResult]]]:
    """Evaluate model across all splits. Returns metrics and predictions per split."""
    print(f"\nEvaluating model '{label}'")
    model, tokenizer = loader()
    metrics = {}
    all_predictions = {}

    try:
        for split_name in SPLIT_NAMES:
            split_metrics, predictions = evaluate_split(
                model, tokenizer, datasets[split_name], debug=debug
            )
            metrics[split_name] = split_metrics
            all_predictions[split_name] = predictions
    finally:
        del model, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return metrics, all_predictions


# ----------------------------------------------------------------------
# Layer combination generation
# ----------------------------------------------------------------------
@dataclass
class LayerConfig:
    """Configuration for a model with stacked adapters."""

    name: str
    sft: str | None = None
    grpo: str | None = None
    kd: str | None = None


def generate_layer_combinations(
    sft_path: str | None, grpo_path: str | None, kd_path: str | None, is_student: bool
) -> List[LayerConfig]:
    """Generate sequential layer combinations up to the highest layer provided."""
    configs = [LayerConfig("raw")]

    if sft_path:
        configs.append(LayerConfig("raw+sft", sft=sft_path))
        if grpo_path and not is_student:
            configs.append(LayerConfig("raw+sft+grpo", sft=sft_path, grpo=grpo_path))
        if kd_path and is_student:
            configs.append(LayerConfig("raw+sft+kd", sft=sft_path, kd=kd_path))

    return configs


# ----------------------------------------------------------------------
# Plotting helpers
# ----------------------------------------------------------------------
def plot_grouped_bars(metrics: Dict, group_keys, extract_fn, title, output_path: Path):
    labels = list(metrics.keys())
    x = np.arange(len(group_keys))
    width = 0.8 / max(len(labels), 1)

    plt.figure(figsize=(8, 5))

    for i, label in enumerate(labels):
        vals = extract_fn(metrics[label])
        offsets = x - 0.4 + width / 2 + i * width
        plt.bar(offsets, vals, width, label=label)

    plt.xticks(x, group_keys)
    plt.ylim(0, 1)
    plt.ylabel("Accuracy")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


# ----------------------------------------------------------------------
# Wandb logging helpers
# ----------------------------------------------------------------------
def create_predictions_table(predictions: List[PredictionResult]) -> "wandb.Table":
    """Create a wandb Table from prediction results."""
    import wandb

    # Get all answer keys from first prediction
    answer_keys = sorted(predictions[0].nll_scores.keys()) if predictions else []

    columns = ["question", "gold", "predicted", "correct", "type"] + [
        f"nll_{k}" for k in answer_keys
    ]
    table = wandb.Table(columns=columns)

    for p in predictions:
        row = [
            p.question[:200] + "..." if len(p.question) > 200 else p.question,
            p.gold,
            p.predicted,
            p.correct,
            p.example_type,
        ] + [p.nll_scores.get(k, float("nan")) for k in answer_keys]
        table.add_data(*row)

    return table


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    set_seed(SEED)

    # Setup output directory
    eval_dir = Path(__file__).resolve().parent
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = eval_dir / "outputs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Conditional wandb init
    if args.wandb:
        import wandb

        wandb.init(project="small-but-mighty-eval", name=f"eval-{run_id}")

    # Load datasets
    datasets = {
        "sft_train": load_sft_splits(seed=SEED)["train"],
        "grpo_train": load_grpo_splits(seed=SEED)["train"],
        "eval_test": load_eval_splits(seed=SEED)["test"],
    }

    # Generate layer combinations
    layer_configs = generate_layer_combinations(
        sft_path=args.sft_adapter,
        grpo_path=args.grpo_adapter,
        kd_path=args.kd_adapter,
        is_student=(args.base == "student"),
    )

    # Evaluate each configuration
    all_metrics = {}
    all_predictions = {}

    for cfg in layer_configs:
        label = f"{args.base}-{cfg.name}"

        def loader(base=args.base, sft=cfg.sft, grpo=cfg.grpo, kd=cfg.kd):
            return load_model_with_adapters(base, sft, grpo, kd)

        metrics, predictions = evaluate_model_across_splits(
            label, loader, datasets, debug=args.debug
        )
        all_metrics[label] = metrics
        all_predictions[label] = predictions

        # Log to wandb
        if args.wandb:
            import wandb

            # Log accuracy metrics
            for split_name, split_metrics in metrics.items():
                for metric_name, value in split_metrics.items():
                    wandb.log({f"{label}/{split_name}/{metric_name}": value})

            # Log predictions table for eval_test split (most interesting for error analysis)
            table = create_predictions_table(predictions["eval_test"])
            wandb.log({f"{label}/predictions": table})

    # Save plots
    plot_grouped_bars(
        all_metrics,
        ["sft_train", "grpo_train", "eval_test"],
        lambda m: [m[s]["all"] for s in ["sft_train", "grpo_train", "eval_test"]],
        "Accuracy by split",
        run_dir / "accuracy_by_split.png",
    )
    plot_grouped_bars(
        all_metrics,
        ["original", "ood"],
        lambda m: [m["eval_test"][t] for t in ["original", "ood"]],
        "Eval test accuracy by type",
        run_dir / "accuracy_by_type.png",
    )

    # Save metrics JSON
    metrics_path = run_dir / "metrics.json"
    with metrics_path.open("w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nMetrics saved to: {metrics_path}")

    # Finalize wandb
    if args.wandb:
        import wandb

        wandb.save(str(metrics_path))
        wandb.save(str(run_dir / "accuracy_by_split.png"))
        wandb.save(str(run_dir / "accuracy_by_type.png"))
        wandb.finish()


if __name__ == "__main__":
    main()
