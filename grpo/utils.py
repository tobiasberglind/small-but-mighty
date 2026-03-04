import logging
import sys
from typing import List, Dict, Any
from rich.logging import RichHandler
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text

# Global console for rich printing
console = Console()


def setup_logging(log_level=logging.INFO, log_file=None):
    """Set up rich logging and optional file logging."""
    handlers = [RichHandler(rich_tracebacks=True, console=console)]

    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
        handlers.append(file_handler)

    logging.basicConfig(
        level=log_level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=handlers,
        force=True
    )

    # Quiet down some libraries
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("google").setLevel(logging.WARNING)


def get_logger(name):
    """Get a logger instance."""
    return logging.getLogger(name)


def format_batch_summary(step: int, rewards: List[float], time_taken: float = None) -> Panel:
    """Format a concise batch summary for normal mode."""
    avg_reward = sum(rewards) / len(rewards) if rewards else 0.0
    max_reward = max(rewards) if rewards else 0.0
    min_reward = min(rewards) if rewards else 0.0

    summary = f"[bold cyan]Step {step}[/bold cyan]\n"
    summary += f"  Avg Reward: [green]{avg_reward:.4f}[/green]\n"
    summary += f"  Best: [green]{max_reward:.4f}[/green] | Worst: [yellow]{min_reward:.4f}[/yellow]\n"
    summary += f"  Samples: {len(rewards)}"

    if time_taken:
        summary += f" | Time: {time_taken:.2f}s"

    return Panel(summary, border_style="blue", expand=False)


def format_generation_details(batch_details: List[Dict[str, Any]], rewards: List[float]) -> Table:
    """Format detailed generation information for verbose mode."""
    table = Table(title="Generation Details", show_header=True, header_style="bold magenta")
    table.add_column("#", style="dim", width=3)
    table.add_column("Question", style="cyan", width=40)
    table.add_column("Candidate", style="white", width=40)
    table.add_column("Score", justify="right", style="green", width=8)
    table.add_column("P(Yes)", justify="right", width=10)
    table.add_column("P(No)", justify="right", width=10)
    table.add_column("Decision", width=8)

    for i, detail in enumerate(batch_details):
        # Truncate long text
        question = detail["question"][:80] + "..." if len(detail["question"]) > 80 else detail["question"]
        candidate = detail["candidate"][:80] + "..." if len(detail["candidate"]) > 80 else detail["candidate"]

        # Format logprobs
        if detail["logprob_yes"] is not None:
            p_yes = f"{detail['logprob_yes']:.3f}"
        else:
            p_yes = "N/A"

        if detail["logprob_no"] is not None:
            p_no = f"{detail['logprob_no']:.3f}"
        else:
            p_no = "N/A"

        # Color code decision
        decision = detail["decision"]
        if decision == "Yes":
            decision_styled = f"[green]{decision}[/green]"
        elif decision == "No":
            decision_styled = f"[red]{decision}[/red]"
        else:
            decision_styled = f"[yellow]{decision}[/yellow]"

        table.add_row(
            str(i + 1),
            question,
            candidate,
            f"{detail['score']:.4f}",
            p_yes,
            p_no,
            decision_styled
        )

    return table


def format_prompt_generations(prompt_idx: int, question: str, reference: str,
                              generations: List[str], scores: List[float],
                              details: List[Dict[str, Any]]) -> Panel:
    """Format all generations for a single prompt in verbose mode."""
    best_idx = scores.index(max(scores)) if scores else 0

    content = f"[bold cyan]Question:[/bold cyan] {question}\n\n"
    content += f"[bold yellow]Reference:[/bold yellow] {reference}\n\n"
    content += "[bold magenta]Generations:[/bold magenta]\n"

    for i, (gen, score, detail) in enumerate(zip(generations, scores, details)):
        marker = "★" if i == best_idx else " "

        # Get individual scores
        ind_scores = detail.get("scores", {})
        score_breakdown = " | ".join([f"{k}: {v:.2f}" for k, v in ind_scores.items()])

        # Get decision
        decision = detail.get("decision", "N/A")

        # Get logprobs if available
        logprobs_str = ""
        if "logprobs" in detail:
            parts = []
            for k, v in detail["logprobs"].items():
                yes = f"{v[0]:.2f}" if v[0] is not None else "N/A"
                no = f"{v[1]:.2f}" if v[1] is not None else "N/A"
                parts.append(f"{k[:3].title()}:(Y={yes}, N={no})")
            logprobs_str = " | ".join(parts)

        content += f"\n  {marker} [{i + 1}] Total Score: {score:.4f}\n"
        content += f"       Breakdown: {score_breakdown}\n"
        if logprobs_str:
            content += f"       LogProbs: {logprobs_str}\n"
        else:
            content += f"       Decision: {decision}\n"
        content += f"       [dim]Generation:[/dim] {gen}\n"
        content += f"       [dim]{'-' * 40}[/dim]\n"

    title = f"Prompt {prompt_idx + 1} - Best: Generation {best_idx + 1}"
    return Panel(content, title=title, border_style="green", expand=False)
