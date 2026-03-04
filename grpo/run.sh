#!/bin/bash
# GRPO Training Script

# Load environment variables
if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
fi

# Check for required API key
if [ -z "$GEMINI_API_KEY" ]; then
    echo "Error: GEMINI_API_KEY is not set."
    echo "Please set it in the .env file at the project root:"
    echo "  GEMINI_API_KEY=your_api_key_here"
    exit 1
fi

# Activate virtual environment
source .venv/bin/activate

# Run GRPO training
python grpo/train.py "$@"
