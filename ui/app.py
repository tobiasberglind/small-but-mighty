"""
Streamlit Chat App for Model Comparison
Supports Student and Teacher models with configurable layer combinations.
"""

import gc
import logging
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Thread

import streamlit as st
import torch
import whisper
import tempfile
from transformers import TextIteratorStreamer

# Configure logging for terminal output
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Add repo root to path to import from eval
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Import MODEL_MAP from eval to stay consistent
from eval.eval import MODEL_MAP, load_model_with_adapters  # noqa
from raw_finetuning.config import SYSTEM_PROMPT  # noqa

MODELS_DIR = REPO_ROOT / "models"


def check_exists(path: Path) -> bool:
    """Check if a model directory exists."""
    return path.exists() and path.is_dir()


def get_available_configs(selected_size: str):
    """Get available model configurations based on available LoRA adapters for the selected size."""
    configs = []

    # Path prefix based on size (e.g., "0.5")
    prefix = selected_size.split("B")[0]

    # Dynamically find adapters for this size
    # Expected names: {prefix}_Student_SFT/final, {prefix}_Student_KD/final, etc.
    student_sft = MODELS_DIR / f"{prefix}_Student_SFT" / "final"
    student_kd = MODELS_DIR / f"{prefix}_Student_KD" / "final"
    teacher_sft = MODELS_DIR / f"{prefix}_Teacher_SFT" / "final"
    teacher_grpo = MODELS_DIR / f"{prefix}_Teacher_GRPO" / "final"

    # Base configuration
    configs.append(
        {
            "name": f"Qwen-{selected_size} (Base)",
            "base_type": selected_size,
            "sft_path": None,
            "grpo_path": None,
            "kd_path": None,
        }
    )

    # Student configurations
    if check_exists(student_sft):
        configs.append(
            {
                "name": f"Student-{selected_size} (SFT)",
                "base_type": selected_size,
                "sft_path": str(student_sft),
                "grpo_path": None,
                "kd_path": None,
            }
        )
        if check_exists(student_kd):
            configs.append(
                {
                    "name": f"Student-{selected_size} (SFT+KD)",
                    "base_type": selected_size,
                    "sft_path": str(student_sft),
                    "grpo_path": None,
                    "kd_path": str(student_kd),
                }
            )

    # Teacher configurations
    if check_exists(teacher_sft):
        configs.append(
            {
                "name": f"Teacher-{selected_size} (SFT)",
                "base_type": selected_size,
                "sft_path": str(teacher_sft),
                "grpo_path": None,
                "kd_path": None,
            }
        )
        if check_exists(teacher_grpo):
            configs.append(
                {
                    "name": f"Teacher-{selected_size} (SFT+GRPO)",
                    "base_type": selected_size,
                    "sft_path": str(teacher_sft),
                    "grpo_path": str(teacher_grpo),
                    "kd_path": None,
                }
            )

    return configs


@st.cache_resource
def load_whisper_model():
    """Load the smallest Whisper model (tiny)."""
    return whisper.load_model("tiny")


def transcribe_audio(audio_bytes):
    """Transcribe audio bytes using Whisper tiny."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as temp_audio:
        temp_audio.write(audio_bytes)
        temp_audio.flush()

        model = load_whisper_model()
        result = model.transcribe(temp_audio.name)
        return result["text"].strip()


@contextmanager
def model_context(config: dict, status_placeholder=None):
    """Context manager for loading and cleaning up models.

    Args:
        config: Model configuration dict
        status_placeholder: Optional st.empty() placeholder for status messages.
                          If provided, status will be cleared after loading.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = config["name"]

    logger.info(f"Loading model: {model_name}")
    start_time = time.time()

    # Show loading status
    if status_placeholder:
        status_placeholder.info(f"⏳ Loading {model_name}...")

    # Stage 1: Base model
    logger.info(f"  Loading base model: Qwen-{config['base_type']}")

    model, tokenizer = load_model_with_adapters(
        base_type=config["base_type"],
        sft_path=config.get("sft_path"),
        grpo_path=config.get("grpo_path"),
        kd_path=config.get("kd_path"),
    )

    # Log adapter loading
    adapters = []
    if config.get("sft_path"):
        adapters.append("SFT")
    if config.get("grpo_path"):
        adapters.append("GRPO")
    if config.get("kd_path"):
        adapters.append("KD")

    if adapters:
        logger.info(f"  Loaded adapters: {' → '.join(adapters)}")

    elapsed = time.time() - start_time
    logger.info(f"Model ready: {model_name} (took {elapsed:.1f}s)")

    # Clear the loading status
    if status_placeholder:
        status_placeholder.empty()

    try:
        yield model, tokenizer, device
    finally:
        if model is not None:
            logger.info(f"Unloading model: {model_name}")
            del model
            if device == "cuda":
                gc.collect()
                torch.cuda.empty_cache()


def format_prompt(tokenizer, question: str, use_system: bool = False) -> str:
    """Format question using tokenizer's chat template."""
    messages = (
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        if use_system
        else [{"role": "user", "content": question}]
    )

    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def generate_streaming(
    model, tokenizer, prompt, max_tokens, temp, top_p, use_system=False
):
    """Generate streaming response."""
    logger.info(f"Starting generation (max_tokens={max_tokens}, temp={temp}, top_p={top_p})")
    start_time = time.time()

    formatted = format_prompt(tokenizer, prompt, use_system)
    inputs = tokenizer(formatted, return_tensors="pt", padding=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    input_len = inputs["input_ids"].shape[1]
    logger.info(f"  Input tokens: {input_len}")

    streamer = TextIteratorStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=True
    )
    thread = Thread(
        target=model.generate,
        kwargs={
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
            "max_new_tokens": max_tokens,
            "do_sample": temp > 0.0,
            "temperature": temp if temp > 0.0 else None,
            "top_p": top_p if temp > 0.0 else None,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "streamer": streamer,
        },
    )
    thread.start()

    token_count = 0
    for text in streamer:
        token_count += 1
        yield text
    thread.join()

    elapsed = time.time() - start_time
    tokens_per_sec = token_count / elapsed if elapsed > 0 else 0
    logger.info(f"Generation complete: {token_count} tokens in {elapsed:.1f}s ({tokens_per_sec:.1f} tok/s)")


def render_response(
    model, tokenizer, prompt, max_tokens, temp, top_p, use_system=False
):
    """Render streaming response in Streamlit."""
    placeholder = st.empty()
    status_placeholder = st.empty()
    full_response = ""
    token_count = 0
    start_time = time.time()

    for chunk in generate_streaming(
        model, tokenizer, prompt, max_tokens, temp, top_p, use_system
    ):
        full_response += chunk
        token_count += 1
        elapsed = time.time() - start_time

        placeholder.markdown(full_response + "▌")

        # Show progress every 10 tokens or after 5 seconds
        if token_count % 10 == 0 or elapsed > 5:
            tok_per_sec = token_count / elapsed if elapsed > 0 else 0
            status_placeholder.caption(f"🔄 {token_count} tokens · {elapsed:.1f}s · {tok_per_sec:.1f} tok/s")

    placeholder.markdown(full_response)
    status_placeholder.empty()


def main():
    st.set_page_config(page_title="Model Comparison UI", layout="wide")
    st.title("Model Comparison UI")

    logger.info("=" * 50)
    logger.info("Streamlit app started")

    # Hardware info
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")

    st.sidebar.header("Hardware")
    if device == "cuda":
        st.sidebar.success(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        st.sidebar.info("CPU")
        st.warning("⚠️ Running on CPU. Model loading and inference may take 30-60+ seconds.")

    # Base size selection - show all available model sizes
    # Models will be downloaded automatically on first use
    st.sidebar.header("Base Model")
    available_sizes = list(MODEL_MAP.keys())

    # Default to 1.5B if available, otherwise first available
    default_idx = available_sizes.index("1.5B") if "1.5B" in available_sizes else 0
    selected_size = st.sidebar.selectbox(
        "Select Base Size",
        options=available_sizes,
        index=default_idx,
        help="Select the base Qwen model size (downloads on first use)"
    )

    # Get available configurations for selected size
    configs = get_available_configs(selected_size)
    if not configs:
        st.error(f"No model configurations available for size {selected_size}.")
        return

    # Model selection
    st.sidebar.header("Model Selection")
    model_names = [c["name"] for c in configs]
    selected = st.sidebar.multiselect(
        "Select Configurations to Compare",
        options=model_names,
        default=[model_names[0]] if model_names else [],
        help="Select one or more configurations to compare",
    )

    if not selected:
        st.warning("Please select at least one model.")
        return

    selected_configs = [c for c in configs if c["name"] in selected]

    # Show selected model layers
    with st.sidebar.expander("Selected Models"):
        for cfg in selected_configs:
            layers = [
                l
                for l, p in [  # noqa
                    ("SFT", cfg.get("sft_path")),
                    ("GRPO", cfg.get("grpo_path")),
                    ("KD", cfg.get("kd_path")),
                ]
                if p
            ]
            st.text(cfg["name"])
            if layers:
                st.caption(f"Layers: {' → '.join(layers)}")

    # Generation settings
    st.sidebar.header("Generation Settings")
    max_tokens = st.sidebar.slider("Max Tokens", 50, 512, 256, 50)
    temperature = st.sidebar.slider("Temperature", 0.0, 2.0, 0.7, 0.1)
    top_p = st.sidebar.slider("Top P", 0.1, 1.0, 0.9, 0.05)
    use_system = st.sidebar.checkbox("Use System Prompt", value=True)

    # Input
    st.markdown("---")
    chat_payload = st.chat_input("Enter your question or use the microphone...", accept_audio=True)

    prompt = None
    if chat_payload:
        logger.info(f"Received chat input: {type(chat_payload)}")

        # When accept_audio=True, chat_input returns a ChatInputValue object
        # with .text and .audio attributes
        if hasattr(chat_payload, 'text') and chat_payload.text:
            prompt = chat_payload.text
            logger.info(f"Text prompt: {prompt[:50]}..." if len(prompt) > 50 else f"Text prompt: {prompt}")
        elif hasattr(chat_payload, 'audio') and chat_payload.audio is not None:
            # Audio input
            logger.info("Processing audio input...")
            with st.spinner("Transcribing audio..."):
                prompt = transcribe_audio(chat_payload.audio.getvalue())
                if prompt:
                    st.info(f"Transcribed: {prompt}")
                    logger.info(f"Transcribed: {prompt}")
        elif isinstance(chat_payload, str):
            # Fallback for older Streamlit versions
            prompt = chat_payload
            logger.info(f"String prompt: {prompt[:50]}..." if len(prompt) > 50 else f"String prompt: {prompt}")

    if not prompt:
        return

    # Generate responses
    num_models = len(selected_configs)

    if num_models == 1:
        cfg = selected_configs[0]
        st.subheader(f"{cfg['name']} Response")
        status_placeholder = st.empty()
        with model_context(cfg, status_placeholder) as (model, tokenizer, device):
            render_response(
                model, tokenizer, prompt, max_tokens, temperature, top_p, use_system
            )
    else:
        cols = st.columns(num_models)
        for i, cfg in enumerate(selected_configs):
            with cols[i]:
                st.subheader(cfg["name"])
                status_placeholder = st.empty()
            with model_context(cfg, status_placeholder) as (model, tokenizer, device):
                with cols[i]:
                    render_response(
                        model,
                        tokenizer,
                        prompt,
                        max_tokens,
                        temperature,
                        top_p,
                        use_system,
                    )


if __name__ == "__main__":
    main()
