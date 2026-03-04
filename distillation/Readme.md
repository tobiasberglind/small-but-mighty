# Knowledge Distillation

Scripts for Knowledge Distillation and Hyperparameter Optimization.

## Usage

### 1. Hyperparameter Search
Find optimal parameters using Optuna:
```bash
python distillation/run_distillation.py --teacher <path/to/teacher> --student <path/to/student> --optimize --trials 10 [--sft-teacher <path/to/sft>]
```

### 2. Distillation Training
Run distillation training with specialized hyperparameters:
```bash
# Using search results
python distillation/run_distillation.py --teacher <path/to/teacher> --student <path/to/student> --hyperparams <path/to/best_hyperparams.json>

# Using default hyperparameters (no search results)
python distillation/run_distillation.py --teacher <path/to/teacher> --student <path/to/student>

# With custom run ID
python distillation/run_distillation.py --teacher <path/to/teacher> --student <path/to/student> --run-id <custom_id>
```

### Arguments
- `--teacher`: Path to a LoRA adapter for the teacher (large) base model
- `--student`: Path to a LoRA adapter for the student (small) base model 
- `--sft-teacher`: (Optional) Path to the SFT teacher adapter if using a GRPO teacher
- `--optimize`: Run hyperparameter optimization instead of standard training
- `--trials`: Number of optimization trials (default: 10)
- `--hyperparams`: Path to hyperparameters JSON file
- `--run-id`: Custom run ID for the training run (auto-generated if not provided)

## Outputs
Models and logs are saved to `distilled_models/`.
- Search results: `distilled_models/search/{run_id}/` (includes `best_hyperparams.json`)
- Trained adapters: `distilled_models/models/{run_id}/`

> [!TIP]
> **GPU Support**: Both `hyperparam_search.py` and `run_distillation.py` automatically support CUDA and MPS. On Mac, the scripts will use your M-series GPU for faster training.
