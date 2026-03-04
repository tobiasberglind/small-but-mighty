import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from datasets import Dataset, DatasetDict, load_dataset


def _load_mcq_dataset() -> Dataset:
    base_dir = Path(__file__).resolve().parent
    mcq_path = base_dir / "mcq_dataset.jsonl"
    data_files = {"train": str(mcq_path)}
    ds_dict = load_dataset("json", data_files=data_files)
    # All data is in the single "train" split
    return ds_dict["train"]


def _split_ood_indices(ds: Dataset, seed: int) -> Tuple[List[int], List[int], List[int]]:
    ood_indices = [i for i, row in enumerate(ds) if row.get("type") == "ood"]
    rng = random.Random(seed)
    shuffled = ood_indices[:]
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(0.6 * n)
    n_val = int(0.1 * n)
    n_test = n - n_train - n_val

    ood_train = shuffled[:n_train]
    ood_val = shuffled[n_train: n_train + n_val]
    ood_test = shuffled[n_train + n_val: n_train + n_val + n_test]
    return ood_train, ood_val, ood_test


def _group_variant_indices(ds: Dataset) -> Dict[int, List[int]]:
    """
    Return mapping from variant_id to list of dataset row indices for in-domain items.
    """
    by_variant: Dict[int, List[int]] = defaultdict(list)
    for i, row in enumerate(ds):
        if row.get("type") == "original" and row.get("variant_id") is not None:
            by_variant[int(row["variant_id"])].append(i)
    return dict(by_variant)


def load_sft_splits(seed: int = 42) -> DatasetDict:
    ds = _load_mcq_dataset()
    variant_indices = _group_variant_indices(ds)

    sft_train_ids = variant_indices.get(0, [])
    sft_val_ids = variant_indices.get(2, [])

    return DatasetDict(
        {
            "train": ds.select(sft_train_ids),
            "val": ds.select(sft_val_ids),
        }
    )


def load_grpo_splits(seed: int = 42) -> DatasetDict:
    ds = _load_mcq_dataset()
    variant_indices = _group_variant_indices(ds)
    ood_train_ids, ood_val_ids, _ = _split_ood_indices(ds, seed=seed)

    grpo_train_ids: List[int] = []
    grpo_train_ids.extend(variant_indices.get(0, []))
    grpo_train_ids.extend(variant_indices.get(1, []))
    grpo_train_ids.extend(ood_train_ids)

    grpo_val_ids: List[int] = []
    grpo_val_ids.extend(variant_indices.get(2, []))
    grpo_val_ids.extend(ood_val_ids)

    return DatasetDict(
        {
            "train": ds.select(grpo_train_ids),
            "val": ds.select(grpo_val_ids),
        }
    )


def load_eval_splits(seed: int = 42) -> DatasetDict:
    ds = _load_mcq_dataset()
    variant_indices = _group_variant_indices(ds)
    _, _, ood_test_ids = _split_ood_indices(ds, seed=seed)

    eval_test_ids: List[int] = []
    eval_test_ids.extend(variant_indices.get(3, []))
    eval_test_ids.extend(ood_test_ids)

    return DatasetDict({"test": ds.select(eval_test_ids)})
