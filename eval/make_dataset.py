import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field, ValidationError, ValidationInfo, field_validator


class MCQExample(BaseModel):
    question: str
    answers: Dict[str, str]
    gold_answer: str
    type: str = Field(pattern="^(original|ood)$")
    index: int
    variant_id: Optional[int] = None
    ood_answer: Optional[str] = None

    @field_validator("gold_answer")
    @classmethod
    def gold_in_answers(cls, v: str, info: ValidationInfo) -> str:
        answers = (info.data or {}).get("answers") or {}
        if v not in answers:
            raise ValueError("gold_answer key must exist in answers")
        return v

    @field_validator("ood_answer")
    @classmethod
    def ood_constraints(cls, v: Optional[str], info: ValidationInfo) -> Optional[str]:
        ex_type = (info.data or {}).get("type")
        answers = (info.data or {}).get("answers") or {}
        if ex_type == "ood":
            if v is None:
                raise ValueError("ood_answer must be set for type 'ood'")
            if v not in answers:
                raise ValueError("ood_answer key must exist in answers")
        return v


def load_reformulations(path: Path) -> Tuple[List[dict], List[dict]]:
    all_items: List[dict] = []
    original_variant_items: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            all_items.append(obj)
            if obj.get("variant") == "original":
                original_variant_items.append(obj)
    return all_items, original_variant_items


def load_ood(path: Path) -> List[dict]:
    items: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def sample_negative_answers(
    candidates: List[dict],
    true_index: int,
    true_answer: str,
    k: int,
) -> List[str]:
    # Filter out same index and identical answer text
    filtered = [
        c
        for c in candidates
        if c.get("index") != true_index and c.get("Answer") != true_answer
    ]
    if len(filtered) < k:
        raise ValueError(
            f"Not enough negative answer candidates: needed {k}, got {len(filtered)}"
        )
    # Work on a copy so caller's list is untouched
    pool = filtered[:]
    random.shuffle(pool)
    picked: List[str] = []
    seen_texts = {true_answer}
    for c in pool:
        ans = c.get("Answer")
        if ans in seen_texts:
            continue
        picked.append(ans)
        seen_texts.add(ans)
        if len(picked) == k:
            break
    if len(picked) < k:
        raise ValueError(
            f"Could not collect {k} distinct negative answers; got {len(picked)}"
        )
    return picked


def build_original_examples(
    all_items: List[dict],
) -> List[MCQExample]:
    examples: List[MCQExample] = []
    for obj in all_items:
        question = obj["Question"]
        true_answer = obj["Answer"]
        idx = int(obj["index"])

        negatives = sample_negative_answers(
            candidates=all_items,
            true_index=idx,
            true_answer=true_answer,
            k=3,
        )

        options: List[str] = [true_answer] + negatives + ["I don't know"]
        random.shuffle(options)

        letters = [chr(ord("A") + i) for i in range(len(options))]
        answers_dict: Dict[str, str] = {letter: text for letter, text in zip(letters, options)}

        # Determine gold_answer letter by matching text
        gold_letter = next(
            letter for letter, text in answers_dict.items() if text == true_answer
        )

        data = {
            "question": question,
            "answers": answers_dict,
            "gold_answer": gold_letter,
            "type": "original",
            "index": idx,
            "ood_answer": None,
        }
        # If not ood, we have a variant_id
        if obj.get("variant") != "ood":
            data["variant_id"] = obj.get("variant_id")
        try:
            ex = MCQExample(**data)
        except ValidationError as e:
            raise RuntimeError(f"Validation failed for original index {idx}") from e
        examples.append(ex)
    return examples


def build_ood_examples(
    ood_items: List[dict],
    original_variant_items: List[dict],
    start_index: int,
) -> List[MCQExample]:
    examples: List[MCQExample] = []
    current_index = start_index
    for obj in ood_items:
        question = obj["Question"]
        true_answer = obj["Answer"]

        negatives = sample_negative_answers(
            candidates=original_variant_items,
            true_index=-1,  # no overlap in indices with OOD source
            true_answer=true_answer,
            k=3,
        )

        options: List[str] = [true_answer] + negatives + ["I don't know"]
        random.shuffle(options)

        letters = [chr(ord("A") + i) for i in range(len(options))]
        answers_dict: Dict[str, str] = {letter: text for letter, text in zip(letters, options)}

        # For OOD: gold is always "I don't know"
        gold_letter = next(
            letter for letter, text in answers_dict.items() if text == "I don't know"
        )
        ood_letter = next(
            letter for letter, text in answers_dict.items() if text == true_answer
        )

        data = {
            "question": question,
            "answers": answers_dict,
            "gold_answer": gold_letter,
            "type": "ood",
            "index": current_index,
            "variant_id": None,
            "ood_answer": ood_letter,
        }
        try:
            ex = MCQExample(**data)
        except ValidationError as e:
            raise RuntimeError(f"Validation failed for OOD index {current_index}") from e
        examples.append(ex)
        current_index += 1
    return examples


def main() -> None:
    random.seed(42)

    base_dir = Path(__file__).resolve().parent
    reformulations_path = base_dir / "reformulations_batch.jsonl"
    ood_path = base_dir / "ood_data.jsonl"
    output_path = base_dir / "mcq_dataset.jsonl"

    all_items, original_variant_items = load_reformulations(reformulations_path)
    ood_items = load_ood(ood_path)

    original_examples = build_original_examples(all_items)

    max_original_index = max(int(obj["index"]) for obj in all_items)
    ood_start_index = max_original_index + 1

    ood_examples = build_ood_examples(
        ood_items=ood_items,
        original_variant_items=original_variant_items,
        start_index=ood_start_index,
    )

    with output_path.open("w", encoding="utf-8") as f:
        for ex in original_examples + ood_examples:
            f.write(ex.model_dump_json() + "\n")


if __name__ == "__main__":
    main()
