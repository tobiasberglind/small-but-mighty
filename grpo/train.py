import os
import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, HfArgumentParser
from peft import LoraConfig, get_peft_model
from trl import GRPOTrainer, GRPOConfig as TRLGRPOConfig
import time

from config import GRPOConfig
from data_loader import get_grpo_dataset
from reward import GeminiJudge
from training_visualization import VisualizationCallback
from utils import setup_logging, get_logger

logger = get_logger(__name__)


def train_grpo(config: GRPOConfig = None, resume_from_checkpoint: str = None):
    # 1. Parse Configuration if not provided
    if config is None:
        parser = HfArgumentParser(GRPOConfig)
        if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
            config = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))[0]
        else:
            config = parser.parse_args_into_dataclasses()[0]

    # Override config if argument provided
    if resume_from_checkpoint is not None:
        config.resume_from_checkpoint = resume_from_checkpoint

    # Append timestamp to output directory
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    config.output_dir = os.path.join(config.output_dir, timestamp)


    os.makedirs(config.output_dir, exist_ok=True)

    setup_logging(log_file=os.path.join(config.output_dir, config.log_file_name))
    logger.info(f"Starting GRPO training with config: {config}")

    # 2. Initialize Reward Function (Gemini Judge)
    judge = None

    # 3. Load Model and Tokenizer
    model_path = config.model_name_or_path

    # Check if it's a directory that has a LoRA adapter; validate config is readable
    adapter_path = None
    potential_paths = []
    if os.path.isdir(model_path):
        if os.path.exists(os.path.join(model_path, "final", "adapter_config.json")):
            potential_paths.append(os.path.join(model_path, "final"))
        if os.path.exists(os.path.join(model_path, "adapter_config.json")):
            potential_paths.append(model_path)

    for p in potential_paths:
        try:
            from peft import PeftConfig
            # Try to read adapter config to ensure it's valid JSON
            _ = PeftConfig.from_pretrained(p)
            adapter_path = p
            logger.info(f"Detected LoRA adapter at: {adapter_path}")
            break
        except Exception as e:
            logger.warning(f"Found adapter_config.json at {p} but failed to read it as a PEFT adapter (will treat as full model). Reason: {type(e).__name__}: {e}")

    # Enforce presence of a valid LoRA adapter; do not run with full model only
    if adapter_path is None:
        logger.error(
            "No valid LoRA adapter found. Expected an adapter_config.json at either '<model_path>/final' or '<model_path>'. "
            "Please provide a valid LoRA adapter directory. Aborting training."
        )
        raise RuntimeError("LoRA adapter required but not found or invalid.")

    # Determine base model

    from peft import PeftConfig, PeftModel
    peft_config_loaded = PeftConfig.from_pretrained(adapter_path)
    base_model_path = peft_config_loaded.base_model_name_or_path
    logger.info(f"Loading base model {base_model_path} for adapter {adapter_path}")

    # Load tokenizer 
    tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"

    # Initialize Judge with tokenizer
    judge = GeminiJudge(config, tokenizer)

    # Load model
    torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch_dtype,
        device_map="auto",
        trust_remote_code=True
    )

    # Apply adapter and merge

    logger.info("Loading and merging LoRA adapter...")
    try:
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
        logger.info("Adapter merged successfully.")
    except Exception as e:
        logger.error(f"Failed to load/merge LoRA adapter from {adapter_path}. Aborting. Reason: {type(e).__name__}: {e}")
        raise

    # 4. Configure LoRA
    if config.use_lora:
        logger.info("Configuring LoRA")
        peft_config = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
            bias="none",
            lora_dropout=config.lora_dropout,
        )
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()
    else:
        peft_config = None

    # 5. Load Dataset
    logger.info(f"Dataset selection flag include_val_and_test={config.include_val_and_test}")
    dataset = get_grpo_dataset(config)

    # 6. Configure GRPOTrainer
    # TRL's GRPOConfig is different from our wrapper config
    training_args = TRLGRPOConfig(
        output_dir=config.output_dir,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        num_generations=config.num_generations,
        max_prompt_length=512,
        max_completion_length=config.max_completion_length,
        max_steps=config.max_steps,
        num_train_epochs=config.num_epochs if config.max_steps == -1 else 0,
        save_steps=500,
        logging_steps=1,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        beta=config.beta,
        report_to="none", # We use our own logging
        remove_unused_columns=False, # Essential for passing extra columns like 'answer' to reward func
    )

    # 7. Initialize Trainer
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=judge.compute_rewards,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer, # TRL renamed tokenizer to processing_class in recent versions
        peft_config=peft_config if config.use_lora else None,
    )

    # Add visualization callback
    viz_callback = VisualizationCallback(judge, config, config.num_generations)
    trainer.add_callback(viz_callback)

    # 8. Train
    logger.info("Starting training...")

    if config.resume_from_checkpoint:
        logger.info(f"Resuming from checkpoint: {config.resume_from_checkpoint}")
    trainer.train(resume_from_checkpoint=config.resume_from_checkpoint)

    trainer.train()

    # 9. Save
    logger.info(f"Saving model to {config.output_dir}/{config.model_save_name}")
    trainer.save_model(os.path.join(config.output_dir, config.model_save_name))

    logger.info("Training complete!")

    return os.path.join(config.output_dir, config.model_save_name)


if __name__ == "__main__":
    train_grpo()
