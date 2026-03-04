"""
Hyperparameter Optimization for Qwen-2.5 Fine-tuning
Uses Transformers' built-in hyperparameter search with Optuna.
"""
import gc
import json
import os
from dataclasses import dataclass
from pathlib import Path
import sys

import optuna
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)

sys.path.append(str(Path(__file__).parent.parent))

from dataset.preprocessing_utils import preprocess_function
from config import (
    SEED,
    HyperparamSearchConfig, InfrastructureConfig, generate_run_id
)
from data_helpers import load_sft_mcq_dataset


@dataclass
class SearchConfig:
    """Configuration for hyperparameter search."""
    # Search hyperparameters
    per_device_train_batch_size: int = HyperparamSearchConfig.per_device_train_batch_size
    gradient_accumulation_steps: int = HyperparamSearchConfig.gradient_accumulation_steps
    num_epochs: int = HyperparamSearchConfig.num_epochs
    sample_size: int = HyperparamSearchConfig.sample_size
    n_trials: int = HyperparamSearchConfig.n_trials
    n_jobs: int = HyperparamSearchConfig.n_jobs


def load_sample_dataset(config: SearchConfig):
    """Load MCQ SFT splits with optional sampling."""
    return load_sft_mcq_dataset(seed=SEED, sample_size=config.sample_size)


def model_init(trial=None, model_name: str = None):
    """Initialize model for hyperparameter search."""
    # Clear GPU cache and run garbage collection before creating new model
    gc.collect()
    torch.cuda.empty_cache()

    # LoRA hyperparameters - search ranges or defaults matching finetune.py
    if trial is not None:
        lora_r = trial.suggest_int("lora_r", 4, 16, step=4)
        lora_alpha = trial.suggest_int("lora_alpha", 16, 64, step=16)
        lora_dropout = trial.suggest_float("lora_dropout", 0.0, 0.15)
    else:
        # Defaults matching regular training
        lora_r = 4
        lora_alpha = 32
        lora_dropout = 0.05

    # Load model with device_map for memory efficiency
    # Note: low_cpu_mem_usage removed to avoid meta tensor issues during hyperparameter search
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float16,
        load_in_8bit=True,
        device_map="auto",
        trust_remote_code=True,
    )

    # Apply LoRA configuration
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )

    model = get_peft_model(model, lora_config)

    # Enable gradient checkpointing to save memory during backward pass
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()

    return model


def hp_space(trial):
    """Define hyperparameter search space."""
    return {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 5e-4, log=True),
        "warmup_ratio": trial.suggest_float("warmup_ratio", 0.03, 0.1),
        "weight_decay": trial.suggest_float("weight_decay", 0.0, 0.1),
    }


def run_hyperparameter_search(config: SearchConfig, model_name: str, run_id: str = None):
    """Run hyperparameter search using Transformers' built-in method."""

    # Generate run ID if not provided
    if run_id is None:
        run_id = generate_run_id()

    # Setup output directory
    output_dir = InfrastructureConfig.get_search_output_dir(run_id)
    os.makedirs(output_dir, exist_ok=True)

    print("="*60)
    print("Starting Hyperparameter Search")
    print("="*60)
    print(f"Run ID: {run_id}")
    print(f"Output directory: {output_dir}")

    # Force GPU usage
    if not torch.cuda.is_available():
        raise RuntimeError("GPU is required for hyperparameter search. No CUDA device found.")

    print(f"Using CUDA GPU: {torch.cuda.get_device_name(0)}")

    print(f"Sample size: {config.sample_size} examples")
    print(f"Number of trials: {config.n_trials}")

    # Load dataset and tokenizer (use global constants)
    print(f"\nLoading dataset and tokenizer for {model_name}...")
    dataset = load_sample_dataset(config)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    print(f"Dataset sizes: Train={len(dataset['train'])}, Validation={len(dataset['validation'])}")

    # Tokenize dataset (uses global MAX_LENGTH from preprocess_function)
    print("Tokenizing dataset...")
    tokenized_dataset = dataset.map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True,
        remove_columns=dataset["train"].column_names,
        desc="Tokenizing",
    )

    # Training arguments aligned with finetune.py
    # Note: No output_dir needed since save_strategy="no"
    training_args = TrainingArguments(
        output_dir=output_dir,  # Required by Trainer, but nothing saved due to save_strategy="no"
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        eval_strategy="epoch",
        save_strategy="no",
        report_to="none",
        fp16=True,
        seed=SEED,  # Global seed for reproducibility
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
    )

    # Trainer removed here as it's redundant and consumes GPU memory before the search loop.
    # Individual trials create their own trainers.

    # Run hyperparameter search (using Optuna with persistent storage)
    print("\nStarting hyperparameter search...")
    print("This may take a while...\n")

    # Use SQLite-backed Optuna study so searches can be resumed after interruption
    study_db_path = os.path.join(output_dir, "optuna_study.db")
    study_storage = f"sqlite:///{study_db_path}"
    study_name = run_id

    study = optuna.create_study(
        storage=study_storage,
        study_name=study_name,
        direction="minimize",
        load_if_exists=True,
    )

    def run_trial(trial: optuna.trial.Trial):
        """Run a single trial in an isolated scope to ensure memory is freed."""
        # 1. Suggest hyperparameters
        lr = trial.suggest_float("learning_rate", 1e-5, 5e-4, log=True)
        warmup = trial.suggest_float("warmup_ratio", 0.03, 0.1)
        wd = trial.suggest_float("weight_decay", 0.0, 0.1)

        # 2. Initialize model
        model = model_init(trial=trial, model_name=model_name)

        # 3. Configure training
        trial_training_args = TrainingArguments(
            output_dir=os.path.join(output_dir, f"trial_{trial.number}"),
            num_train_epochs=config.num_epochs,
            per_device_train_batch_size=config.per_device_train_batch_size,
            per_device_eval_batch_size=config.per_device_train_batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            eval_strategy="epoch",
            save_strategy="no",
            report_to="none",
            fp16=True,
            logging_steps=10,
            seed=SEED,
            learning_rate=lr,
            warmup_ratio=warmup,
            weight_decay=wd,
            gradient_checkpointing=True,
            optim="paged_adamw_8bit",
        )

        # 4. Run training
        trial_trainer = Trainer(
            model=model,
            args=trial_training_args,
            train_dataset=tokenized_dataset["train"],
            eval_dataset=tokenized_dataset["validation"],
            data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
        )

        trial_trainer.train()
        eval_metrics = trial_trainer.evaluate()
        val_loss = eval_metrics.get("eval_loss")

        # 5. Exhaustive Cleanup
        # Delete large objects explicitly
        del trial_trainer
        del model

        # Multiple rounds of GC and cache clearing to be safe
        for _ in range(3):
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

        return float("inf") if val_loss is None else float(val_loss)

    def objective(trial: optuna.trial.Trial):
        """Optuna objective function wrapper."""
        try:
            return run_trial(trial)
        except Exception as e:
            print(f"\nTrial {trial.number} failed with error: {e}")
            # Ensure cleanup even on failure
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            return float("inf")

    try:
        study.optimize(objective, n_trials=config.n_trials)
    except KeyboardInterrupt:
        # Allow graceful stop on Ctrl+C and keep the study DB for resume
        print("\nKeyboardInterrupt received — stopping study and saving progress.")
        # optuna automatically persists trials to the SQLite DB
    finally:
        # Save best parameters (if any trials completed)
        best_params = study.best_params if study.best_trial is not None else {}
        best_params_path = os.path.join(output_dir, "best_hyperparams.json")
        with open(best_params_path, "w") as f:
            json.dump(best_params, f, indent=2)

        print(f"\nBest hyperparameters saved to: {best_params_path}")
        print("\n" + "="*60)
        print("Hyperparameter Search Complete (or stopped)")
        print("="*60)
        print(f"\nRun ID: {run_id}")
        print(f"Output directory: {output_dir}")
        print(f"\nBest hyperparameters saved to: {best_params_path}")
        if best_params:
            print("\nBest Parameters:")
            for key, value in best_params.items():
                print(f"  {key}: {value}")
            print(f"\nBest objective value: {study.best_value}")
        else:
            print("\nNo completed trials yet. Resume the search to continue.")

    return run_id, best_params


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Hyperparameter Optimization for Qwen-2.5 Fine-tuning")
    parser.add_argument(
        "provided_run_id",
        type=str,
        nargs='?',
        default=None,
        help="Run ID from hyperparameter search to resume",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        required=True,
        help="Base model name (e.g., Qwen/Qwen2.5-7B-Instruct)",
    )

    args = parser.parse_args()
    run_hyperparameter_search(SearchConfig(), run_id=args.provided_run_id, model_name=args.model_name)

