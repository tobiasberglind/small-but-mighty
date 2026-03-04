"""
Helper utilities for building SFT-ready datasets from the MCQ evaluation splits.
"""
from typing import Dict, Optional

from datasets import Dataset, DatasetDict

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from eval.utils import load_sft_splits
from config import SEED, SYSTEM_PROMPT


def _example_to_messages(example: Dict) -> Dict:
    """Convert a raw MCQ entry into a chat-style messages payload."""
    question = example.get("question", "")
    answers = example.get("answers") or {}
    gold_key = example.get("gold_answer")

    if gold_key is None or gold_key not in answers:
        raise ValueError("Example missing gold answer text.")

    user_content = question or ""
    assistant_content = answers[gold_key]

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ]
    }


def _format_split(split: Dataset, desc: str) -> Dataset:
    """Apply chat formatting to a HF Dataset split."""
    keep_cols = ["messages"]
    formatted = split.map(
        _example_to_messages,
        remove_columns=[col for col in split.column_names if col not in keep_cols],
        desc=desc,
    )
    return formatted


def _maybe_sample(split: Dataset, sample_size: Optional[int]) -> Dataset:
    """Optionally sample the first N examples from a split."""
    if sample_size is None or sample_size <= 0 or sample_size >= len(split):
        return split
    return split.select(range(sample_size))


def load_sft_mcq_dataset(seed: int = SEED, sample_size: Optional[int] = None) -> DatasetDict:
    """Load MCQ SFT splits formatted as chat messages."""
    splits = load_sft_splits(seed=seed)

    train = _format_split(splits["train"], desc="Formatting MCQ train split")
    val = _format_split(splits["val"], desc="Formatting MCQ val split")

    print(f"Original sizes: Train={len(train)}, Validation={len(val)}")

    train = _maybe_sample(train, sample_size)
    val = _maybe_sample(val, sample_size)

    print(f"Loaded {len(train)} train and {len(val)} validation examples from MCQ splits.")

    return DatasetDict({"train": train, "validation": val})

