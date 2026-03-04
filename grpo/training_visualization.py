import os
import time
import json
import matplotlib.pyplot as plt
from transformers import TrainerCallback

from config import GRPOConfig
from reward import GeminiJudge
from utils import get_logger, console, format_batch_summary, format_prompt_generations

logger = get_logger(__name__)


class VisualizationCallback(TrainerCallback):
    """Callback to display training progress visualization."""

    def __init__(self, judge: GeminiJudge, config: GRPOConfig, num_generations: int):
        self.judge = judge
        self.config = config
        self.num_generations = num_generations
        self.last_log_time = time.time()

        # Tracking metrics
        self.history = {
            "steps": [],
            "rewards": [],
            "accuracy": [],
            "completeness": [],
            "clarity": [],
            "length_penalty": []
        }

        # Ensure output directory exists for plots
        os.makedirs(config.output_dir, exist_ok=True)

    def on_log(self, args, state, control, logs=None, **kwargs):
        """Called when logging occurs."""
        if logs is None or not hasattr(self.judge, "last_batch_details"):
            return

        # Get detailed batch info from judge
        batch_details = self.judge.last_batch_details
        if not batch_details:
            return

        # Calculate time since last log
        current_time = time.time()
        time_taken = current_time - self.last_log_time
        self.last_log_time = current_time

        # Extract scores
        scores = [detail["score"] for detail in batch_details]
        avg_reward = sum(scores) / len(scores) if scores else 0.0

        # Extract component scores if available
        avg_accuracy = 0.0
        avg_completeness = 0.0
        avg_clarity = 0.0
        avg_len_penalty = 0.0

        if batch_details and "scores" in batch_details[0]:
            avg_accuracy = sum(d["scores"].get("accuracy", 0) for d in batch_details) / len(batch_details)
            avg_completeness = sum(d["scores"].get("completeness", 0) for d in batch_details) / len(batch_details)
            avg_clarity = sum(d["scores"].get("clarity", 0) for d in batch_details) / len(batch_details)
            avg_len_penalty = sum(d["scores"].get("length_penalty", 0) for d in batch_details) / len(batch_details)

        # Update history
        step = state.global_step
        self.history["steps"].append(step)
        self.history["rewards"].append(avg_reward)
        self.history["accuracy"].append(avg_accuracy)
        self.history["completeness"].append(avg_completeness)
        self.history["clarity"].append(avg_clarity)
        self.history["length_penalty"].append(avg_len_penalty)

        # Log metrics to file
        logger.info(
            f"Step {step}: Reward={avg_reward:.4f}, Accuracy={avg_accuracy:.4f}, "
            f"Completeness={avg_completeness:.4f}, Clarity={avg_clarity:.4f}, "
            f"Length Penalty={avg_len_penalty:.4f}"
        )

        # Save history and plot
        self._save_plot()

        # Normal mode: just show summary
        summary = format_batch_summary(step, scores, time_taken)
        console.print(summary)

        # Verbose mode: show detailed generation info
        if self.config.verbose:
            console.print("\n")

            # Group generations by prompt
            # Each prompt has num_generations completions
            num_prompts = len(batch_details) // self.num_generations

            for prompt_idx in range(num_prompts):
                start_idx = prompt_idx * self.num_generations
                end_idx = start_idx + self.num_generations

                prompt_details = batch_details[start_idx:end_idx]
                prompt_scores = scores[start_idx:end_idx]

                # All should have same question and reference
                question = prompt_details[0]["question"]
                reference = prompt_details[0]["reference"]
                generations = [d["candidate"] for d in prompt_details]

                # Show formatted output for this prompt
                panel = format_prompt_generations(
                    prompt_idx,
                    question,
                    reference,
                    generations,
                    prompt_scores,
                    prompt_details,
                )
                console.print(panel)
                console.print("")  # Add spacing

    def _save_plot(self):
        """Save training history plot and data."""
        # Save JSON data
        history_path = os.path.join(self.config.output_dir, "reward_history.json")
        with open(history_path, "w") as f:
            json.dump(self.history, f, indent=2)

        # Create plot
        plt.figure(figsize=(12, 8))

        # Plot Total Reward
        plt.subplot(2, 1, 1)
        plt.plot(self.history["steps"], self.history["rewards"], "b-", label="Total Reward")
        plt.title("Training Progress")
        plt.ylabel("Total Reward")
        plt.grid(True, alpha=0.3)
        plt.legend()

        # Plot Components
        plt.subplot(2, 1, 2)
        plt.plot(self.history["steps"], self.history["accuracy"], "g-", label="Accuracy", alpha=0.7)
        plt.plot(self.history["steps"], self.history["completeness"], "orange", label="Completeness", alpha=0.7)
        plt.plot(self.history["steps"], self.history["clarity"], "purple", label="Clarity", alpha=0.7)
        plt.plot(self.history["steps"], self.history["length_penalty"], "r--", label="Length Penalty", alpha=0.7)
        plt.xlabel("Step")
        plt.ylabel("Component Scores")
        plt.grid(True, alpha=0.3)
        plt.legend()

        plt.tight_layout()

        # Save plot
        plot_path = os.path.join(self.config.output_dir, "reward_plot.png")
        plt.savefig(plot_path)
        plt.close()
