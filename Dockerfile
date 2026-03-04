FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime

# Set working directory
WORKDIR /app

# Copy requirements first for better Docker layer caching
COPY requirements.txt .

# Install system dependencies and Python dependencies
RUN apt-get update && apt-get install -y ffmpeg && rm -rf /var/lib/apt/lists/* && \
    pip install --no-cache-dir --upgrade pip && \
    grep -v "google-cloud-aiplatform" requirements.txt > requirements_filtered.txt && \
    pip install --no-cache-dir -r requirements_filtered.txt

# Download base models during build (large but ensures ready-to-use)
# This downloads Qwen2.5-Instruct models: 0.5B, 1.5B, 7B
RUN huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct && \
    huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct && \
    huggingface-cli download Qwen/Qwen2.5-7B-Instruct

# Copy only necessary files for the Streamlit app
COPY ui/ ./ui/
COPY eval/ ./eval/
COPY raw_finetuning/config.py ./raw_finetuning/config.py
COPY models/ ./models/

# Expose Streamlit port
EXPOSE 8501

# Run Streamlit app
ENTRYPOINT ["streamlit", "run", "ui/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
