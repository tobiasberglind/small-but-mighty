# Models Directory

This directory stores LoRA adapters for the Teacher and Student models.

## Expected Directory Structure

Adapters should be prefixed with their base model size (e.g., `0.5`, `1.5`, `7`):

- `0.5_Student_SFT/`: LoRA adapter from Supervised Fine-Tuning.
- `0.5_Student_KD/`: LoRA adapter from Knowledge Distillation step.
- `7_Teacher_SFT/`: LoRA adapter from Supervised Fine-Tuning.
- `7_Teacher_GRPO/`: LoRA adapter from GRPO step.

## Model Pipelines

The app applies adapters in the following order:

- **Student**: `Base Model` → `Student_SFT` → `Student_KD`
- **Teacher**: `Base Model` → `Teacher_SFT` → `Teacher_GRPO`
