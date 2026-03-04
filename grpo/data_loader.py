import json
import os
from typing import Iterable, List

from datasets import Dataset

from utils import get_logger
from config import SYSTEM_PROMPT
from eval.utils import load_grpo_splits

logger = get_logger(__name__)


def load_jsonl(file_path):
    """Load data from a JSONL file."""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def _extract_question_text(example: dict) -> str:
    """Return the user-facing question text (without MCQ options, matching SFT format)."""
    if "Question" in example:
        return example["Question"]

    base_question = example.get("question")
    if base_question is None:
        raise KeyError("Question text missing from example")

    return base_question


def _extract_reference_answer(example: dict) -> str:
    """Return the reference answer text used by the reward model."""
    # Priority 1: Direct "gold_answer" key (if it contains the full text)
    # Some datasets might put the full text in "gold_answer" directly.
    if "gold_answer" in example and isinstance(example["gold_answer"], str) and len(example["gold_answer"]) > 1:
        return example["gold_answer"]

    # Priority 2: "answers" dict + "gold_answer" key (MCQ format)
    # This is the standard format for the MCQ dataset:
    # "answers": {"A": "...", "B": "..."}, "gold_answer": "B"
    answers = example.get("answers")
    gold_key = example.get("gold_answer")

    if isinstance(answers, dict) and gold_key in answers:
        return answers[gold_key]

    # Priority 3: Fallback to other keys if standard format fails

    if "Answer" in example:
        return example["Answer"]

    if "answer" in example:
        return example["answer"]

    raise KeyError(f"Reference answer missing from example. Keys found: {list(example.keys())}")


def _format_for_trl(examples: Iterable[dict]) -> Dataset:
    formatted_data = []
    for item in examples:
        question_text = _extract_question_text(item)
        reference_answer = _extract_reference_answer(item)

        formatted_data.append(
            {
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": question_text},
                ],
                "answer": reference_answer,
            }
        )

    return Dataset.from_list(formatted_data)


def _load_direct_dataset(config) -> Dataset:
    logger.info("Loading dataset from %s (deprecated direct path)", config.dataset_path)

    if not os.path.exists(config.dataset_path):
        raise FileNotFoundError(f"Dataset not found at {config.dataset_path}")

    raw_data = load_jsonl(config.dataset_path)
    logger.info("Loaded %d total examples from file", len(raw_data))

    def _split_label(item):
        return item.get("source_split", "train")

    if config.include_val_and_test:
        allowed_splits = {"train", "validation", "test"}
        mode_desc = "train+validation+test"
    else:
        allowed_splits = {"train"}
        mode_desc = "train-only"

    filtered = [item for item in raw_data if _split_label(item) in allowed_splits]
    split_counts = {}
    for item in filtered:
        split_counts[_split_label(item)] = split_counts.get(_split_label(item), 0) + 1
    logger.info(
        "Training split selection mode: %s. Counts: %s | Filtered examples: %d",
        mode_desc,
        split_counts,
        len(filtered),
    )

    if config.test_mode:
        limit = max(1, int(len(filtered) * 0.1))
        logger.info("Test mode enabled: using first %d examples", limit)
        filtered = filtered[:limit]

    return _format_for_trl(filtered)


def get_grpo_dataset(config):
    """Load and prepare the dataset for GRPO training using eval split logic."""

    if config.dataset_path:
        return _load_direct_dataset(config)

    logger.info("Building GRPO dataset via eval.utils.load_grpo_splits (seed=%d)", config.seed)

    splits = load_grpo_splits(seed=config.seed)
    train_split = splits["train"]

    # Hugging Face Dataset -> list of dicts for formatting convenience
    raw_examples: List[dict] = list(train_split)

    if config.include_val_and_test:
        logger.info("include_val_and_test=True -> appending validation split to training data")
        raw_examples.extend(list(splits["val"]))

    logger.info("Total selected examples before test-mode truncation: %d", len(raw_examples))

    if config.test_mode:
        limit = max(1, int(len(raw_examples) * 0.1))
        logger.info("Test mode enabled: using first %d examples", limit)
        raw_examples = raw_examples[:limit]

    return _format_for_trl(raw_examples)
