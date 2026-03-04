# Model Comparison UI

A Streamlit-based application for comparing different LLM configurations (Student/Teacher base models and LoRA adapters).

## Key Features
- **Side-by-Side Comparison**: Load and query multiple configurations simultaneously.
- **Base Size Selector**: Choose between 0.5B, 1.5B, and 7B model sizes in the sidebar.
- **Voice Input**: Native microphone support with **Whisper `tiny`** transcription.
- **Dynamic Config**: Automatically detects and filters compatible LoRA adapters from `models/` based on the selected base size.

## Requirements
- `ffmpeg` (system dependency for audio transcription)
- Requirements from root `requirements.txt`

## Usage
Run from the repository root:
```bash
streamlit run ui/app.py
```

> [!TIP]
> **Hardware Acceleration**: The app automatically detects and uses CUDA (NVIDIA) or MPS (Apple Silicon) if available. Check the sidebar for the current hardware status.

> [!NOTE]
> The app expects LoRA adapters to be placed in `models/` using the naming convention specified in [models/README.md](../models/README.md). It automatically looks for a `final/` subdirectory if present.
