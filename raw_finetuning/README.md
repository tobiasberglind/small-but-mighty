# Raw Fine-Tuning

Scripts for Supervised Fine-Tuning (SFT) and Hyperparameter Optimization.

## Usage

### 1. Hyperparameter Search

Find optimal parameters using Optuna:

```bash
python raw_finetuning/hyperparam_search.py --model-name Qwen/Qwen2.5-7B-Instruct [optional_run_id]
```

### 2. SFT Training

Run training with specialized hyperparameters:

```bash
# Using search results
python raw_finetuning/finetune.py --model-name Qwen/Qwen2.5-7B-Instruct --search-run-id <run_id>

# Using a JSON file
python raw_finetuning/finetune.py --model-name Qwen/Qwen2.5-7B-Instruct --hyperparams <path/to/params.json>

# Using direct hyperparameters (no search results)
python raw_finetuning/finetune.py --model-name Qwen/Qwen2.5-7B-Instruct --no-hyperparams
```

## Outputs

Models and logs are saved to `raw_finetuning/outputs/`.

- Search results: `outputs/search/{run_id}/` (includes `best_params.json`).
- Trained adapters: `outputs/models/{run_id}/final`.

> [!TIP]
> **GPU Support**: Both `hyperparam_search.py` and `finetune.py` automatically support CUDA and MPS. On Mac, the scripts will use your M-series GPU for faster training.
