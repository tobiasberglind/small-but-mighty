"""
Qwen-2.5 7B Instruct Fine-tuning Script with LoRA
Uses standard Hugging Face Trainer for supervised fine-tuning on QA data.
"""
import argparse
import json
import os
from dataclasses import dataclass, field
from typing import Optional

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from dataset.preprocessing_utils import preprocess_function
from config import (
    SEED,
    Hyperparameters, InfrastructureConfig, generate_run_id
)
from data_helpers import load_sft_mcq_dataset


@dataclass
class TrainingConfig:
    """Complete training configuration combining hyperparameters and infrastructure."""
    # Hyperparameters (affect results)
    lora_r: int = Hyperparameters.lora_r
    lora_alpha: int = Hyperparameters.lora_alpha
    lora_dropout: float = Hyperparameters.lora_dropout
    learning_rate: float = Hyperparameters.learning_rate
    warmup_ratio: float = Hyperparameters.warmup_ratio
    weight_decay: float = Hyperparameters.weight_decay
    per_device_train_batch_size: int = Hyperparameters.per_device_train_batch_size
    gradient_accumulation_steps: int = Hyperparameters.gradient_accumulation_steps
    num_epochs: int = Hyperparameters.num_epochs

    # Infrastructure (affect speed/resources, not results)
    eval_steps: float = InfrastructureConfig.eval_steps
    save_steps: float = InfrastructureConfig.save_steps
    save_total_limit: int = InfrastructureConfig.save_total_limit
    logging_steps: int = InfrastructureConfig.logging_steps


def load_hyperparams_from_json(json_path: str) -> dict:
    """Load hyperparameters from JSON file."""
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Hyperparameters file not found: {json_path}")

    with open(json_path, 'r') as f:
        params = json.load(f)

    print(f"Loaded hyperparameters from {json_path}:")
    for key, value in params.items():
        print(f"  {key}: {value}")

    return params


def detect_device():
    """Detect and configure device settings."""
    if torch.cuda.is_available():
        print(f"Using CUDA GPU: {torch.cuda.get_device_name(0)}")
        return True, True  # use_fp16, use_device_map
    elif torch.backends.mps.is_available():
        print("Using Apple Silicon GPU (MPS)")
        return False, True  # Keep float32 for MPS stability
    else:
        print("Using CPU")
        return False, False


def prepare_model_and_tokenizer(config: TrainingConfig, model_name: str):
    """Load base model and tokenizer, apply LoRA with 8-bit quantization."""
    use_fp16, use_device_map = detect_device()

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Vocab size: {tokenizer.vocab_size}")

    # Load model with quantization if CUDA, or half precision if MPS
    if torch.cuda.is_available():
        model_kwargs = dict(load_in_8bit=True, device_map="auto")
    elif torch.backends.mps.is_available():
        model_kwargs = dict(torch_dtype=torch.float16, device_map="auto")
    else:
        model_kwargs = dict(device_map=None)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        **model_kwargs
    )

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )

    model = get_peft_model(model, lora_config)

    # Enable gradient checkpointing to save memory during training
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()

    model.print_trainable_parameters()

    return model, tokenizer, use_fp16


def save_hyperparameters(config: TrainingConfig, output_dir: str):
    """Save hyperparameters to the output directory."""
    hyperparams = {
        "lora_r": config.lora_r,
        "lora_alpha": config.lora_alpha,
        "lora_dropout": config.lora_dropout,
        "learning_rate": config.learning_rate,
        "warmup_ratio": config.warmup_ratio,
        "weight_decay": config.weight_decay,
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "num_epochs": config.num_epochs,
    }

    hyperparams_path = os.path.join(output_dir, "hyperparams.json")
    with open(hyperparams_path, 'w') as f:
        json.dump(hyperparams, f, indent=2)

    print(f"Hyperparameters saved to: {hyperparams_path}")


def train(config: TrainingConfig, model_name: str, run_id: str = None):
    """Execute training with the given configuration."""
    # Generate run ID if not provided
    if run_id is None:
        run_id = generate_run_id()

    # Setup output directory
    output_dir = InfrastructureConfig.get_model_output_dir(run_id)
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "="*60)
    print("Starting Qwen-2.5 Fine-tuning")
    print("="*60)
    print(f"Run ID: {run_id}")
    print(f"Output directory: {output_dir}\n")

    # Save hyperparameters
    save_hyperparameters(config, output_dir)

    # Load dataset from MCQ SFT splits
    print("\nLoading dataset from MCQ splits...")
    dataset = load_sft_mcq_dataset(seed=SEED)

    # Prepare model and tokenizer
    print(f"\nPreparing model and tokenizer: {model_name}...")
    model, tokenizer, use_fp16 = prepare_model_and_tokenizer(config, model_name)

    # Tokenize dataset (uses global MAX_LENGTH)
    print("\nTokenizing dataset...")
    tokenized_dataset = dataset.map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True,
        remove_columns=dataset["train"].column_names,
        desc="Tokenizing",
    )

    # Create training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        warmup_ratio=config.warmup_ratio,
        weight_decay=config.weight_decay,
        logging_steps=config.logging_steps,
        eval_strategy="steps",
        eval_steps=config.eval_steps,
        save_strategy="steps",
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none",
        fp16=use_fp16,
        logging_first_step=True,
        overwrite_output_dir=True,
        seed=SEED,  # Global seed for reproducibility
    )

    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["validation"],
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
        processing_class=tokenizer,
    )

    # Train
    print("\nStarting training...\n")
    trainer.train()

    # Save final model
    final_model_path = f"{output_dir}/final"
    trainer.save_model(final_model_path)
    tokenizer.save_pretrained(final_model_path)

    print(f"Vocab size after training: {tokenizer.vocab_size}")

    print(f"\n{'='*60}")
    print(f"Training complete! Model saved to: {final_model_path}")
    print("="*60 + "\n")

    return run_id


def main():
    """Main entry point with argument parsing."""
    parser = argparse.ArgumentParser(description="Fine-tune Qwen-2.5 on QA dataset")
    parser.add_argument(
        "--search-run-id",
        type=str,
        help="Run ID from hyperparameter search to load best hyperparameters from",
    )
    parser.add_argument(
        "--hyperparams",
        type=str,
        help="Path to hyperparameters JSON file (overrides --search-run-id)",
    )
    parser.add_argument(
        "--no-hyperparams",
        action="store_true",
        help="Use default hyperparameters instead of loading from file",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        help="Custom run ID for this training run (auto-generated if not provided)",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        required=True,
        help="Base model name (e.g., Qwen/Qwen2.5-7B-Instruct)",
    )

    args = parser.parse_args()

    # Create config with defaults
    config = TrainingConfig()

    # Optionally load hyperparameters from JSON
    if not args.no_hyperparams:
        hyperparams_path = None

        # Determine hyperparameters path
        if args.hyperparams:
            hyperparams_path = args.hyperparams
        elif args.search_run_id:
            hyperparams_path = os.path.join(
                InfrastructureConfig.get_search_output_dir(args.search_run_id),
                "best_hyperparams.json"
            )

        if hyperparams_path:
            try:
                hyperparams = load_hyperparams_from_json(hyperparams_path)
                # Update config with loaded hyperparameters
                for key, value in hyperparams.items():
                    if hasattr(config, key):
                        setattr(config, key, value)
                print()
            except FileNotFoundError as e:
                print(f"Warning: {e}")
                print("Continuing with default hyperparameters\n")
        else:
            print("No hyperparameters file specified, using defaults\n")
    else:
        print("Using default hyperparameters\n")

    # Run training
    train(config, run_id=args.run_id, model_name=args.model_name)


if __name__ == "__main__":
    main()
