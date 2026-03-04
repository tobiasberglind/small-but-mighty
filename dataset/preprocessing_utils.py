"""
Centralized preprocessing utilities for tokenization.
"""
from typing import Dict

# Import constants from raw_finetuning config
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent / "raw_finetuning"))
from config import MAX_LENGTH


def preprocess_function(examples, tokenizer, max_length: int = MAX_LENGTH) -> Dict:
    """Tokenize the messages using tokenizer's chat template.

    Properly masks the system and user prompts so the model only learns to generate the assistant's response.

    Args:
        examples: Batch of examples with 'messages' field
        tokenizer: Hugging Face tokenizer with chat template support
        max_length: Maximum sequence length

    Returns:
        Dictionary with tokenized input_ids, attention_mask, and labels
    """
    # Apply chat template to format messages
    texts = []
    for messages in examples["messages"]:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            contnue_final_message=False,
        )
        texts.append(text)

    # Tokenize the formatted texts
    tokenized = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding="max_length",
    )

    # Create labels with proper masking
    labels = []
    for i, messages in enumerate(examples["messages"]):
        # Get the full tokenized sequence
        input_ids = tokenized["input_ids"][i]

        # Tokenize everything except the assistant's response to find where to start unmasking
        messages_without_answer = messages[:-1]  # System + User only
        prompt_text = tokenizer.apply_chat_template(
            messages_without_answer,
            tokenize=False,
            add_generation_prompt=True  # Adds the assistant header
        )
        prompt_tokens = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        prompt_len = len(prompt_tokens)

        # Create labels: -100 for everything before assistant response and padding
        label = [
            -100 if (j < prompt_len or input_ids[j] == tokenizer.pad_token_id) else input_ids[j]
            for j in range(len(input_ids))
        ]
        labels.append(label)

    tokenized["labels"] = labels
    return tokenized
