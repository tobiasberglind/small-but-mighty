# Small but Mighty

Small but Mighty is a fine-tuning and knowledge distillation pipeline for the Qwen model family to improve performance within a specific domain.

## Hardware Requirements

The pipeline expects that you are using a Linux environment and a GPU with at least the capabilities of a RTX 3090 (24GB VRAM). Minimum storage needed is 50GB to build the Docker image locally.

## Project Structure

- [**ui/**](ui/README.md): Streamlit application for model evaluation and comparison.
- [**models/**](models/README.md): Storage for LoRA adapters and model pipeline definitions.
- [**raw_finetuning/**](raw_finetuning/README.md): Scripts for SFT and hyperparameter optimization.
- [**grpo/**](grpo/README.md): Scripts for GRPO alignment.
- [**eval/**](eval/README.md): Evaluation logic and datasets (all splits).

## Pipeline Overview

```mermaid
graph TD
    T_Base[Teacher Base] --> T_SFT[Teacher SFT]
    T_SFT --> T_GRPO[Teacher GRPO]
    S_Base[Student Base] --> S_SFT[Student SFT]
    T_GRPO -.->|Distillation| S_KD[Student KD]
    S_SFT --> S_KD
```

---

## Getting Started

### Installation

1. **Clone and Setup Environment**:

   ```bash
   git clone git@gitlab.liu.se:TDDE19_teachers/projects-2025/small-but-mighty.git
   cd small-but-mighty
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Datasets and models (Git LFS)**:

   ```bash
   git lfs install
   git lfs pull
   ```

### Running the comparison UI with Docker (Recommended)

The Docker image includes all necessary system dependencies, the trained LoRA adapters, and the base Qwen models.

1. **Build**:

   ```bash
   docker build -t small-but-mighty .
   ```

   Note that this will take a while as it downloads the base models.

2. **Run**:

   ```bash
   docker run --gpus all -p 8501:8501 small-but-mighty
   ```

   > [!NOTE]
   > The `--gpus all` flag is required for CUDA (NVIDIA GPU) support. If you are running Docker on Mac, hardware passthrough for MPS (Apple Silicon) is not supported, and the app will run on the CPU.
3. **Access**:

   Open `http://localhost:8501` in your browser. Select the base models and LoRA adapters you want to compare and use the chat to ask questions to the models. The UI also supports voice input using the Whisper model for speech-to-text.

## Running the pipeline

For running individual steps of the pipeline to retrain the models, see the READMEs in the respective folders. Note that you need to have all requirements installed, and that the specific versions are compatible with Linux environments only.

## License

MIT
