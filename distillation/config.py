"""
Shared configuration for knowledge distillation.
Separates hyperparameters (affect results) from infrastructure settings (affect speed/resources).
"""
from dataclasses import dataclass
from datetime import datetime
import torch


# Global constants
SEED = 42
SYSTEM_PROMPT = "You are a helpful assistant for a Samsung Smart TV."
DATASET_PATH = "dataset/remote/processed_data.jsonl"
MAX_LENGTH = 384


def generate_run_id() -> str:
    """Generate a unique run ID based on timestamp."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


@dataclass
class TrainingConfig:
    """
    Training configuration for knowledge distillation.
    """

    temperature: float = 0.8
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    num_epochs: int = 2

    # On-Policy Knowledge Distillation hyperparameters
    lamda: float = 1.0

    # Optimization
    learning_rate: float = 1e-5


@dataclass
class InfrastructureConfig:
    """Settings that affect speed/resources but not training results.

    These are infrastructure concerns and don't need hyperparameter tuning.
    """
    # Model paths (required - provided via CLI)
    teacher_model_name: str
    student_model_name: str
    teacher_sft_model: str | None = None  # Optional: SFT adapter for GRPO teacher
    dataset_path: str = DATASET_PATH

    # Data processing
    max_length: int = MAX_LENGTH

    # Device settings
    device: str | None = None
    dtype: torch.dtype = torch.bfloat16

    @staticmethod
    def get_model_output_dir(run_id: str) -> str:
        """Get output directory for a distillation training run."""
        return f"distilled_models/models/{run_id}"

    @staticmethod
    def get_models_base_dir() -> str:
        """Root directory for all distilled model runs."""
        return "distilled_models/models"
