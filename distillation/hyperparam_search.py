"""
Hyperparameter search for Knowledge Distillation.
"""
import os
import sys
import json
import gc
import time
import torch
import optuna
from trl import GKDConfig, GKDTrainer

# Add the project root to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dataset.preprocessing_utils import preprocess_function
from raw_finetuning.data_helpers import load_sft_mcq_dataset
from distillation.config import SEED, generate_run_id


def run_hyperparam_search(distiller, n_trials: int = 10, run_id: str = None):
    """
    Run hyperparameter search using Optuna.

    Args:
        distiller: An instance of the DistillationTrainer class.
        n_trials: Number of trials to run.
        run_id: Unique identifier for the run.
    """

    if run_id is None:
        run_id = generate_run_id()

    # Output directory for search results
    search_dir = os.path.join("distilled_models", "search", run_id)
    os.makedirs(search_dir, exist_ok=True)

    print("=" * 60)
    print("Starting Hyperparameter Search")
    print("=" * 60)
    print(f"Run ID: {run_id}")
    print(f"Output directory: {search_dir}")

    # Ensure teacher is loaded (only once)
    if distiller.teacher is None:
        distiller.load_teacher()

    def objective(trial):
        # 1. Suggest Hyperparameters
        learning_rate = trial.suggest_float("learning_rate", 2e-6, 1e-4, log=True)
        temperature = trial.suggest_float("temperature", 0.9, 2.5)
        lamda = trial.suggest_float("lamda", 0.05, 0.7)
        warmup_ratio = trial.suggest_float("warmup_ratio", 0.03, 0.18)

        print(f"\nTrial {trial.number}: LR={learning_rate}, Temp={temperature}, Lambda={lamda}, Warmup={warmup_ratio}")

        # 2. Reload Student (to start fresh)
        if distiller.student is not None:
            del distiller.student
            gc.collect()
            torch.cuda.empty_cache()

        distiller.load_student()

        # Resize teacher if needed (idempotent if already resized)
        student_vocab_size = distiller.student.get_output_embeddings().weight.shape[0]
        teacher_vocab_size = distiller.teacher.get_output_embeddings().weight.shape[0]

        if student_vocab_size != teacher_vocab_size:
            print(f"Resizing teacher embeddings from {teacher_vocab_size} to {student_vocab_size}")
            if hasattr(distiller.teacher, 'get_base_model'):
                distiller.teacher.get_base_model().resize_token_embeddings(student_vocab_size)
            else:
                distiller.teacher.resize_token_embeddings(student_vocab_size)

        # Trial output dir
        trial_output_dir = os.path.join(search_dir, f"trial_{trial.number}")

        # 3. Prepare Data
        dataset = load_sft_mcq_dataset(seed=SEED)
        columns_to_remove = [col for col in dataset["train"].column_names if col != "messages"]

        train_dataset = dataset["train"].map(
            lambda x: preprocess_function(x, distiller.tokenizer),
            batched=True,
            remove_columns=columns_to_remove,
            desc="Tokenizing Train",
        )

        val_dataset = dataset["validation"].map(
            lambda x: preprocess_function(x, distiller.tokenizer),
            batched=True,
            remove_columns=columns_to_remove,
            desc="Tokenizing Validation",
        )

        # 4. Configure Training

        training_args = GKDConfig(
            output_dir=trial_output_dir,
            learning_rate=learning_rate,
            per_device_train_batch_size=distiller.per_device_train_batch_size,
            per_device_eval_batch_size=distiller.per_device_train_batch_size,
            gradient_accumulation_steps=distiller.gradient_accumulation_steps,
            num_train_epochs=1,
            warmup_ratio=warmup_ratio,
            weight_decay=distiller.weight_decay,

            # GKD specific args
            temperature=temperature,
            lmbda=lamda,

            max_new_tokens=256,

            # System args
            bf16=(distiller.dtype == torch.bfloat16),
            fp16=(distiller.dtype == torch.float16),
            logging_steps=10,
            report_to="none",
            remove_unused_columns=False,
            optim="adamw_torch",
            save_strategy="no",
            gradient_checkpointing=True,
            seed=SEED,
        )

        # 5. Train
        try:
            trainer = GKDTrainer(
                model=distiller.student,
                teacher_model=distiller.teacher,
                args=training_args,
                processing_class=distiller.tokenizer,
                train_dataset=train_dataset,
                eval_dataset=val_dataset,
            )

            trainer.train()

            # 6. Evaluate
            print(f"Evaluating Trial {trial.number}...")
            torch.cuda.empty_cache()
            eval_metrics = trainer.evaluate()
            val_loss = eval_metrics.get("eval_loss")

            print(f"Trial {trial.number} Validation Loss: {val_loss:.4f}")

            # Cleanup
            del trainer
            gc.collect()
            torch.cuda.empty_cache()

            return val_loss

        except Exception as e:
            print(f"Trial {trial.number} failed: {e}")
            # Return a high value to indicate failure (since we are minimizing)
            return float("inf")

    # Use SQLite-backed Optuna study
    study_db_path = os.path.join(search_dir, "optuna_study.db")
    study_storage = f"sqlite:///{study_db_path}"
    study_name = run_id

    study = optuna.create_study(
        storage=study_storage,
        study_name=study_name,
        direction="minimize",
        load_if_exists=True,
    )

    # Callback to save best params every 5 trials
    def save_best_callback(study, trial):
        if trial.number % 5 == 0 and study.best_trial:
            output_path = os.path.join(search_dir, f"best_hyperparams_trial_{trial.number}.json")
            results = {
                "value": study.best_trial.value,
                "params": study.best_trial.params,
                "run_id": run_id,
                "n_trials_completed": len(study.trials)
            }
            with open(output_path, "w") as f:
                json.dump(results, f, indent=4)
            print(f"Intermediate best hyperparameters saved to {output_path}")

    try:
        study.optimize(objective, n_trials=n_trials, callbacks=[save_best_callback])
    except KeyboardInterrupt:
        print("\nKeyboardInterrupt received — stopping study.")
    finally:
        print("Best trial:")
        if study.best_trial:
            trial = study.best_trial
            print(f"  Value: {trial.value}")
            print(f"  Params: {trial.params}")

            # Save best hyperparameters
            output_path = os.path.join(search_dir, "best_hyperparams.json")

            results = {
                "value": trial.value,
                "params": trial.params,
                "run_id": run_id,
                "n_trials_completed": len(study.trials)
            }

            with open(output_path, "w") as f:
                json.dump(results, f, indent=4)

            print(f"Best hyperparameters saved to {output_path}")
        else:
            print("No trials completed.")
