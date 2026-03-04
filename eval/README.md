# Evaluation Script

## Installation

Install requirements from the project root:

```bash
pip install -r requirements.txt
```

Run the evaluation script from the repository root:

```bash
python eval/eval.py --base <0.5B|1.5B|7B|student|teacher> [OPTIONS]
```

> [!TIP]
> **GPU Support**: The script automatically detects and uses CUDA or MPS.

## Arguments

### Required

- `--base`: Base model type or size. Can be a specific size (`0.5B`, `1.5B`, `7B`), or a role (`student` for 1.5B, `teacher` for 7B).

### Optional

- `--sft-adapter`: Path to SFT LoRA adapter directory. Automatically checks for a `final/` subdirectory.
- `--grpo-adapter`: Path to GRPO LoRA adapter directory. Automatically checks for a `final/` subdirectory.
- `--kd-adapter`: Path to KD LoRA adapter directory. Automatically checks for a `final/` subdirectory.
- `--wandb`: Enable Weights & Biases logging.
- `--debug`: Enable debug output for tokenization and NLL calculation.

## Examples

Evaluate 0.5B student model with SFT adapter:
```bash
python eval.py --base 0.5B --sft-adapter models/0.5_Student_SFT
```

Evaluate teacher (7B) model with SFT and GRPO adapters:
```bash
python eval.py --base 7B --sft-adapter models/7_Teacher_SFT --grpo-adapter models/7_Teacher_GRPO
```

Evaluate 1.5B student model with SFT and KD adapters:
```bash
python eval.py --base 1.5B --sft-adapter models/1.5_Student_SFT --kd-adapter models/1.5_Student_KD
```

With wandb logging:
```bash
python eval.py --base student --sft-adapter /path/to/sft/adapter --wandb
```

## Output

Results are saved to `eval/outputs/<timestamp>/`:
- `metrics.json`: Accuracy metrics for all splits and configurations
- `accuracy_by_split.png`: Bar chart comparing accuracy across splits
- `accuracy_by_type.png`: Bar chart comparing accuracy by example type (original/ood)
