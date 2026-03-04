import os
from dataclasses import dataclass, field
from typing import Optional
from dotenv import load_dotenv

import sys
from pathlib import Path

# Add parent directory to path to import from raw_finetuning
sys.path.append(str(Path(__file__).parent.parent))

from raw_finetuning.config import SYSTEM_PROMPT, SEED

load_dotenv()


@dataclass
class GRPOConfig:
    """Configuration for GRPO training with Gemini Judge."""

    # Model Configuration
    model_name_or_path: str = field(
        default="models/7_Teacher_SFT",
        metadata={"help": "Path to the SFT model or HuggingFace model ID"}
    )

    # Data Configuration
    dataset_path: Optional[str] = field(
        default="eval/mcq_dataset.jsonl",
        metadata={"help": "Optional override JSONL dataset path; leave unset to use eval split logic."}
    )
    include_val_and_test: bool = field(
        default=False,
        metadata={"help": "include validation and test splits in training (source_split in ['validation','test']), else train on examples where source_split=='train' or missing."}
    )

    # Training Configuration
    learning_rate: float = field(
        default=6e-6,
        metadata={"help": "Learning rate for training"}
    )
    batch_size: int = field(
        default=4,
        metadata={"help": "Batch size per device"}
    )
    num_generations: int = field(
        default=4,
        metadata={"help": "Number of generations per prompt (group size). Must be divisible by device count if > 1."}
    )
    num_epochs: int = field(
        default=3,
        metadata={"help": "Number of training epochs"}
    )
    max_steps: int = field(
        default=-1,
        metadata={"help": "Maximum number of training steps. Set to -1 to use num_epochs instead."}
    )
    gradient_accumulation_steps: int = field(
        default=4,
        metadata={"help": "Number of gradient accumulation steps"}
    )
    beta: float = field(
        default=0,
        metadata={"help": "KL coefficient. 0.0 means no KL penalty (no ref model needed)."}
    )
    max_completion_length: int = field(
        default=512,
        metadata={"help": "Maximum length of generated completions"}
    )
    temperature: float = field(
        default=0.0,
        metadata={"help": "Temperature used by the Gemini judge when scoring outputs"}
    )

    # LoRA Configuration
    use_lora: bool = field(
        default=True,
        metadata={"help": "Whether to use LoRA"}
    )
    lora_r: int = field(
        default=8,
        metadata={"help": "LoRA R value"}
    )
    lora_alpha: int = field(
        default=32,
        metadata={"help": "LoRA Alpha value"}
    )
    lora_dropout: float = field(
        default=0.1,
        metadata={"help": "LoRA Dropout value"}
    )

    gemini_model: str = field(
        default="gemini-2.0-flash",
        metadata={"help": "Gemini model to use as judge"}
    )
    gemini_api_key: Optional[str] = field(
        default=None,
        metadata={"help": "Gemini API Key (required)."}
    )

    # Reward Weights
    accuracy_weight: float = field(
        default=1.0,
        metadata={"help": "Weight for accuracy reward"}
    )
    completeness_weight: float = field(
        default=0.3,
        metadata={"help": "Weight for completeness reward"}
    )
    clarity_weight: float = field(
        default=0.1,
        metadata={"help": "Weight for clarity reward"}
    )
    length_penalty_weight: float = field(
        default=0.5,
        metadata={"help": "Weight for length penalty"}
    )
    length_threshold: int = field(
        default=495,
        metadata={"help": "Token threshold for length penalty"}
    )

    # System Configuration
    output_dir: str = field(
        default="grpo/output",
        metadata={"help": "Directory to save outputs"}
    )
    log_file_name: str = field(
        default="training.log",
        metadata={"help": "Name of the log file"}
    )
    model_save_name: str = field(
        default="final",
        metadata={"help": "Name of the saved model directory"}
    )

    resume_from_checkpoint: Optional[str] = field(
        default=None,
        metadata={"help": "Path to a checkpoint directory to resume training from"}
    )

    test_mode: bool = field(
        default=False,
        metadata={"help": "Run in test mode (10% data, fewer steps)"}
    )
    verbose: bool = field(
        default=False,
        metadata={"help": "Show detailed generation and scoring information during training"}
    )
    seed: int = field(
        default=SEED,
        metadata={"help": "Random seed"}
    )

    def __post_init__(self):
        # Resolve Gemini API key from environment if not provided
        if self.gemini_api_key is None:
            self.gemini_api_key = os.environ.get("GEMINI_API_KEY")
