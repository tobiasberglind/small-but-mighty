"""
Shared configuration for Qwen-2.5 fine-tuning.
Separates hyperparameters (affect results) from infrastructure settings (affect speed/resources).
"""
from dataclasses import dataclass
from datetime import datetime


# Global constants
SEED = 42
MAX_LENGTH = 512
SYSTEM_PROMPT = "You are a helpful assistant for a Samsung Smart TV."


def generate_run_id() -> str:
    """Generate a unique run ID based on timestamp."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


@dataclass
class Hyperparameters:
    """Hyperparameters that affect training results and model performance.

    These should be tuned via hyperparameter search and affect final model quality.
    """
    # LoRA configuration
    lora_r: int = 8
    lora_alpha: int = 32
    lora_dropout: float = 0.1

    # Optimization
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01

    # Batch size (affects training dynamics and results)
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4  # Effective batch = batch_size × grad_acc × num_gpus

    # Training duration
    num_epochs: int = 3


@dataclass
class InfrastructureConfig:
    """Settings that affect speed/resources but not training results.

    These are infrastructure concerns and don't need hyperparameter tuning.
    """
    # Logging and saving (don't affect model, just observability)
    eval_steps: float = 0.25
    save_steps: float = 0.25
    save_total_limit: int = 3
    logging_steps: int = 50

    # Output paths (using placeholders, actual run_id generated at runtime)
    @staticmethod
    def get_model_output_dir(run_id: str) -> str:
        """Get output directory for a training run."""
        return f"raw_finetuning/outputs/models/{run_id}"

    @staticmethod
    def get_search_output_dir(run_id: str) -> str:
        """Get output directory for a hyperparameter search run."""
        return f"raw_finetuning/outputs/search/{run_id}"


@dataclass
class HyperparamSearchConfig:
    """Hyperparameters specific to search (smaller scale for speed)."""
    # Smaller batch/longer accumulation for memory efficiency during search
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    num_epochs: int = 1  # Short epoch for quick trials

    # Search settings
    sample_size: int = 100  # Use subset of data
    n_trials: int = 10
    n_jobs: int = 1  # Sequential to avoid OOM

