import os
import sys
import optuna
import torch
import gc
import logging
from pathlib import Path
from datetime import datetime

# Ensure repo root is in path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from grpo.config import GRPOConfig
from grpo.train import train_grpo
from eval.eval import load_model, predict_answer
from eval.utils import load_grpo_splits

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def objective(trial):
    # 1. Suggest Hyperparameters
    learning_rate = trial.suggest_float("learning_rate", 1e-7, 1e-4, log=True)
    max_steps = trial.suggest_int("max_steps", 50, 300, step=50)
    num_generations = trial.suggest_categorical("num_generations", [2, 4, 6])
    beta = trial.suggest_categorical("beta", [0.0, 0.01, 0.02, 0.05, 0.1])


    # Generate a unique run ID for this trial
    run_id = f"optuna_trial_{trial.number}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir = os.path.join("grpo", "output", "search", run_id)

    # 2. Create Config
    # We use the default model_name_or_path from GRPOConfig unless overridden here
    # We assume the default points to the correct SFT model
    config = GRPOConfig(
        output_dir=output_dir,
        learning_rate=learning_rate,
        beta=beta,
        max_steps=max_steps,
        num_generations=num_generations,

        num_epochs=2,  # Reduced for faster trials
        log_file_name="training.log",
        model_save_name="final"
    )

    # Allow short debug runs through env flag to save time
    if os.environ.get("GRPO_SHORT_RUN") == "1":
        config.test_mode = True
        # Limit training length aggressively for quick smoke tests
        config.max_steps = 5
        config.num_epochs = 1

    # Clear memory before training
    gc.collect()
    torch.cuda.empty_cache()

    try:
        # 3. Run Training
        logger.info(
            "Starting Trial %d with params: LR=%.3e, MaxSteps=%d, NumGen=%d, Beta=%.3f",
            trial.number,
            learning_rate,
            config.max_steps,
            config.num_generations,
            beta,
        )
        saved_model_path = train_grpo(config)

        # Clear memory after training
        gc.collect()
        torch.cuda.empty_cache()

        # 4. Evaluate
        logger.info(f"Evaluating Trial {trial.number}...")

        model, tokenizer = load_model(saved_model_path, base_model_id=config.model_name_or_path, is_lora=True)

        # Load Validation Data
        # User asked for "validate split inside mcq_dataset.jsonl"
        # We use load_grpo_splits()["val"]
        val_dataset = load_grpo_splits(seed=config.seed)["val"]

        # Evaluate
        correct = 0
        total = 0

        for example in val_dataset:
            try:
                prediction = predict_answer(model, tokenizer, example)
                if prediction == example["gold_answer"]:
                    correct += 1
                total += 1
            except Exception as e:
                logger.error(f"Error predicting answer: {e}")

        accuracy = correct / total if total > 0 else 0.0
        logger.info(f"Trial {trial.number} Accuracy: {accuracy:.4f}")

        # Clear memory again
        del model
        del tokenizer
        gc.collect()
        torch.cuda.empty_cache()

        return accuracy

    except Exception as e:
        logger.error(f"Trial {trial.number} failed: {e}")
        # Return a bad value (0.0 accuracy)
        return 0.0


if __name__ == "__main__":
    # Create study
    study = optuna.create_study(
        direction="maximize", study_name="grpo_optimization",
        storage="sqlite:///grpo_optuna.db", load_if_exists=True)

    # Run optimization
    study.optimize(objective, n_trials=20)

    logger.info("Best trial:")
    trial = study.best_trial
    logger.info(f"  Value: {trial.value}")
    logger.info("  Params: ")
    for key, value in trial.params.items():
        logger.info(f"    {key}: {value}")
