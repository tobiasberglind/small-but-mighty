# GRPO Training

Group Relative Policy Optimization (GRPO) training using Gemini as a judge for reward scoring.

## Prerequisites

Set your Gemini API key in the `.env` file at the project root:

```bash
GEMINI_API_KEY=your_api_key_here
```

## Usage

### Test Mode

Quick validation run on 10% of data:

```bash
./grpo/run.sh --test_mode --max_steps 5
```

### Full Training

Run GRPO training with default parameters:

```bash
./grpo/run.sh
```

### Custom Parameters

Override any config option via command line:

```bash
./grpo/run.sh --learning_rate 1e-5 --num_generations 8 --max_steps 500
```

## Outputs

Models and logs are saved to `grpo/output/`.

- Trained adapters: `output/{timestamp}/final`
- Reward plots: `output/{timestamp}/reward_plot.png`

> [!TIP]
> **GPU Support**: Training automatically uses CUDA if available.
