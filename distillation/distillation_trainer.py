""" 
This module contains a knowledge distillation class. 
It is used to train a student model to mimic a much larger teacher model.
"""

# Imports
import time
from typing import Optional
import torch

from transformers import AutoModelForCausalLM, AutoTokenizer

import os, sys, json
from typing import Optional
from peft import PeftModel, LoraConfig, TaskType, get_peft_model

# Add the project root to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Import GKD Trainer components
from trl import GKDConfig, GKDTrainer

from raw_finetuning.data_helpers import load_sft_mcq_dataset
from distillation.config import SEED, TrainingConfig, InfrastructureConfig

class DistillationTrainer:
    """
    Knowledge Distillation Trainer

    This class trains a student model to mimic a teacher model's behavior
    using Knowledge Distillation.

    """

    def __init__(
        self,
        training_config: TrainingConfig,
        infrastructure_config: InfrastructureConfig,
        hyperparams: Optional[dict] = None,
    ):
        """
        Initialize Knowledge Distillation trainer.

        Args:
            training_config: Training configuration containing hyperparameters
            infrastructure_config: Infrastructure configuration containing model paths and device settings
            hyperparams: Optional dictionary of hyperparameters used for this run (for logging/saving)
        """
        # Store configs
        self.training_config = training_config
        self.infrastructure_config = infrastructure_config
        self.hyperparams = hyperparams

        # Extract values from infrastructure config
        self.student_model_name = infrastructure_config.student_model_name
        self.teacher_model_name = infrastructure_config.teacher_model_name
        self.teacher_sft_model = infrastructure_config.teacher_sft_model
        self.dataset_path = infrastructure_config.dataset_path
        self.device = infrastructure_config.device if infrastructure_config.device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = infrastructure_config.dtype

        # Extract values from training config, use optimized hyperparams if specified
        self.temperature = hyperparams.get("temperature", training_config.temperature) if hyperparams else training_config.temperature
        self.lamda = hyperparams.get("lamda", training_config.lamda) if hyperparams else training_config.lamda
        self.learning_rate = hyperparams.get("learning_rate", training_config.learning_rate) if hyperparams else training_config.learning_rate
        self.warmup_ratio = hyperparams.get("warmup_ratio", training_config.warmup_ratio) if hyperparams else training_config.warmup_ratio
        self.weight_decay = training_config.weight_decay

        self.per_device_train_batch_size = training_config.per_device_train_batch_size
        self.gradient_accumulation_steps = training_config.gradient_accumulation_steps
        self.num_epochs = training_config.num_epochs

        # Initialize model placeholders
        self.tokenizer_name = self.student_model_name
        self.student = None
        self.teacher = None
        self.tokenizer = None 
        self.teacher_tokenizer = None 
        self.base_model_name = None 

    def load_student(self):        
        """ Load student model and its original tokenizer.
            NOTE: It expects LoRA adapter
        """
        print(f"Loading student model: {self.student_model_name}")

        # Find the adapter config path
        adapter_config_path = os.path.join(self.student_model_name, "adapter_config.json")
        is_peft = os.path.exists(adapter_config_path)

        if not is_peft:
            print(f"CRITICAL ERROR: Student model at '{self.student_model_name}' is not a PEFT adapter (missing adapter_config.json).")
            sys.exit(1)

        # Load base model
        try:
            with open(adapter_config_path, 'r') as f:
                adapter_config = json.load(f)
        except Exception as e:
            print(f"CRITICAL ERROR: Could not read adapter config: {e}")
            sys.exit(1)

        base_model_name = adapter_config.get("base_model_name_or_path", "Qwen/Qwen2.5-1.5B-Instruct")
        print(f"Loading base model: {base_model_name}")

        try:
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                device_map="auto" if torch.cuda.is_available() else "auto",
                low_cpu_mem_usage=True,
                torch_dtype=self.dtype,
                use_cache=False,  
                trust_remote_code=True
            )
        except Exception as e:
            print(f"CRITICAL ERROR: Failed to load base model '{base_model_name}': {e}")
            sys.exit(1)

        print(f"Base model loaded successfully.")

        # Load PEFT adapter
        print(f"Loading PEFT adapter: {self.student_model_name}")
        try:
            self.student = PeftModel.from_pretrained(base_model, self.student_model_name)
        except Exception as e:
            print(f"CRITICAL ERROR: Failed to load student adapter: {e}")
            sys.exit(1)

        print(f"PEFT adapter loaded successfully.")

        # Merge and unload the adapter into the base model
        print("Merging LoRA adapter into base model...")
        self.student = self.student.merge_and_unload()
        print("LoRA adapter merged and unloaded successfully.")

        # Configure a new LoRA adapter for training
        print("Configuring new LoRA adapter for training...")
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,  # LoRA rank
            lora_alpha=32,  # LoRA alpha scaling factor
            lora_dropout=0.1,  # LoRA dropout
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
        )
        self.student = get_peft_model(self.student, lora_config)
        self.student.print_trainable_parameters()
        print("New LoRA adapter configured successfully.")

        # Enable gradient checkpointing on student for memory efficiency
        if hasattr(self.student, 'gradient_checkpointing_enable'):
            self.student.gradient_checkpointing_enable()
            print("Gradient checkpointing enabled on student model.")






        # Load student's original tokenizer
        print(f"Loading student's tokenizer from: {self.student_model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.student_model_name, trust_remote_code=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        print(f"Student tokenizer loaded (vocab size: {len(self.tokenizer)})")

        # Ensure student model is on GPU
        if torch.cuda.is_available() and self.device == "cuda":
            try:
                # Check current device
                current_device = next(self.student.parameters()).device
                if current_device.type != "cuda":
                    print(f"Student model is on {current_device}, moving to GPU...")
                    # For models with device_map, we need to disable it first or use a different approach
                    # Try moving to GPU explicitly
                    if hasattr(self.student, 'hf_device_map') and self.student.hf_device_map is not None:
                        # Model uses accelerate device_map, need to handle differently
                        print("Model uses device_map, attempting to move to GPU...")
                        # Try to move each module
                        self.student = self.student.to("cuda")
                    else:
                        self.student = self.student.to("cuda")
                    # Verify
                    new_device = next(self.student.parameters()).device
                    print(f"Student model moved to GPU: {new_device}")
                else:
                    print(f"Student model already on GPU: {current_device}")
            except Exception as e:
                print(f"Warning: Could not verify/move student model to GPU: {e}")
                print(f"Error details: {type(e).__name__}: {e}")

        print("Student model and tokenizer loaded successfully!")


    def load_teacher(self):
        """ Load teacher model.
            NOTE: Expects PEFT adapter (LoRA)
        """
        print(f"Loading teacher model: {self.teacher_model_name}")

        # Find the adapter config path
        adapter_config_path = os.path.join(self.teacher_model_name, "adapter_config.json")
        is_peft = os.path.exists(adapter_config_path)

        if not is_peft:
            print(f"CRITICAL ERROR: Teacher model at '{self.teacher_model_name}' is not a PEFT adapter (missing adapter_config.json).")
            sys.exit(1)

        # Load adapter config
        try:
            with open(adapter_config_path, 'r') as f:
                adapter_config = json.load(f)
        except Exception as e:
            print(f"CRITICAL ERROR: Could not read adapter config: {e}")
            sys.exit(1)

        base_model_name = adapter_config.get("base_model_name_or_path", "Qwen/Qwen2.5-7B-Instruct")
        print(f"Loading base model: {base_model_name}")

        try:
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                load_in_8bit=True,
                device_map={"": 0} if torch.cuda.is_available() else "auto",
                low_cpu_mem_usage=True,
                torch_dtype=self.dtype,
                trust_remote_code=True
            )
        except Exception as e:
            print(f"CRITICAL ERROR: Failed to load base model '{base_model_name}': {e}")
            sys.exit(1)

        print(f"Base model loaded successfully.")

        # Check if we need to load an SFT adapter first (for GRPO teacher)
        if self.teacher_sft_model:
            print(f"Loading SFT adapter for teacher: {self.teacher_sft_model}")
            try:
                self.teacher = PeftModel.from_pretrained(base_model, self.teacher_sft_model)
                print("Merging SFT adapter into teacher base model...")
                self.teacher = self.teacher.merge_and_unload()

                print(f"Loading GRPO adapter for teacher: {self.teacher_model_name}")
                self.teacher = PeftModel.from_pretrained(self.teacher, self.teacher_model_name)
                print("Merging GRPO adapter into teacher model...")
                self.teacher = self.teacher.merge_and_unload()
                print("Successfully merged SFT and GRPO adapters for teacher.")
            except Exception as e:
                print(f"CRITICAL ERROR: Failed to load/merge adapters for teacher: {e}")
                sys.exit(1)
        else:
            # Load PEFT adapter directly
            print(f"Loading PEFT adapter: {self.teacher_model_name}")
            try:
                self.teacher = PeftModel.from_pretrained(base_model, self.teacher_model_name)
            except Exception as e:
                print(f"CRITICAL ERROR: Failed to load teacher adapter: {e}")
                sys.exit(1)

            print(f"PEFT adapter loaded successfully.")

            # Merge and unload the adapter into the base model
            print("Merging LoRA adapter into base model...")
            self.teacher = self.teacher.merge_and_unload()
            print("LoRA adapter merged and unloaded successfully.")

        # Freeze Teacher
        self.teacher.eval()
        for param in self.teacher.parameters():
            param.requires_grad = False

        print("Teacher model loaded successfully!")




    def train(self, epochs: Optional[int] = 2):
        """
        Distill knowledge from the teacher model to the student model using On-Policy Knowledge Distillation.
        """

        # Verify vocabulary consistency
        student_vocab_size = self.student.get_output_embeddings().weight.shape[0]
        teacher_vocab_size = self.teacher.get_output_embeddings().weight.shape[0]
        tokenizer_vocab_size = len(self.tokenizer)  # Student's tokenizer (used for tokenization)

        print(f"\n{'='*60}")
        print("VOCABULARY SIZE VERIFICATION")
        print(f"{'='*60}")
        print(f"Student Config Vocab: {student_vocab_size}")
        print(f"Teacher Config Vocab: {teacher_vocab_size}")
        print(f"Tokenizer Vocab: {tokenizer_vocab_size}")
        print(f"{'='*60}\n")

        # Resize teacher to match student if needed
        if student_vocab_size != teacher_vocab_size:
            print(f"\n[Vocab Mismatch] Resizing teacher embeddings from {teacher_vocab_size} to {student_vocab_size} to match student...")
            print("Note: Teacher is frozen (eval mode), so this only affects inference alignment for distillation.")

            # Resize teacher's embeddings to match student
            # For PEFT models, we need to resize the base model
            if hasattr(self.teacher, 'get_base_model'):
                base_model = self.teacher.get_base_model()
                base_model.resize_token_embeddings(student_vocab_size)
            else:
                self.teacher.resize_token_embeddings(student_vocab_size)

            # Verify resize worked
            new_teacher_vocab_size = self.teacher.get_output_embeddings().weight.shape[0]
            if new_teacher_vocab_size != student_vocab_size:
                raise RuntimeError(
                    f"Failed to resize teacher embeddings. Expected {student_vocab_size}, got {new_teacher_vocab_size}. "
                    "This may indicate the teacher model structure doesn't support resizing."
                )

            print(f"✓ Teacher resized successfully to {new_teacher_vocab_size}")
            teacher_vocab_size = new_teacher_vocab_size
            print(f"Teacher vocab size now matches student: {teacher_vocab_size}\n")

        # 1. Prepare Dataset
        print("\nLoading dataset from MCQ splits...")
        dataset = load_sft_mcq_dataset(seed=SEED)


        # Output directory
        basename = os.path.basename(self.student_model_name.rstrip("/")) or "model"
        model_id = f"{basename}_{int(time.time())}"
        output_dir = os.path.join("distilled_models", "models", model_id)

        training_args = GKDConfig(
            output_dir=output_dir,
            learning_rate=self.learning_rate,
            per_device_train_batch_size=self.per_device_train_batch_size,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            num_train_epochs=epochs,
            warmup_ratio=self.warmup_ratio,
            weight_decay=self.weight_decay,

            # GKD specific args
            temperature=self.temperature,
            lmbda=self.lamda,         
            max_new_tokens=128,

            # System args
            bf16=(self.dtype == torch.bfloat16),
            fp16=(self.dtype == torch.float16),
            logging_steps=1,
            report_to="wandb",
            remove_unused_columns=False, # Important for custom datasets like this
            optim="adamw_torch",
            save_strategy="steps",
            gradient_checkpointing=True,

            save_steps=10,
            save_total_limit=1,
            eval_strategy="no",
            # load_best_model_at_end=True,
            seed=SEED,      
        )

        print("\n" + "="*60)
        print("STARTING GKD TRAINING")
        print("="*60 + "\n")

        # Clear CUDA cache before training
        torch.cuda.empty_cache()

        # 3. Initialize GKDTrainer
        trainer = GKDTrainer(
            model=self.student,
            teacher_model=self.teacher,
            args=training_args,
            processing_class=self.tokenizer,
            train_dataset=dataset["train"],
            eval_dataset=dataset["validation"],
        )

        # 4. Train
        trainer.train()

        # 5. Save
        final_dir = os.path.join(output_dir, "final")
        print(f"Saving model to {final_dir}")
        trainer.save_model(final_dir)
        self.tokenizer.save_pretrained(final_dir)
        print("DISTILLATION TRAINING COMPLETE!")

        return final_dir

    def run(self):
        """
        Run the complete distillation pipeline.
        """
        # Load student model and its tokenizer
        self.load_student()

        # Load teacher model and its tokenizer
        self.load_teacher()

        # Train (student's tokenizer is used for tokenization)
        self.train()
