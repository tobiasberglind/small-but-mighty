#!/usr/bin/env python3
"""
Run knowledge distillation training.
"""
import argparse
import os
import sys
import json

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from distillation.gkd import GKD
from distillation.hyperparam_search import run_hyperparam_search

from distillation.config import TrainingConfig, InfrastructureConfig


def main():
    """Main entry point with argument parsing."""
    parser = argparse.ArgumentParser(description="Run on-policy knowledge distillation training")
    parser.add_argument(
        "--hyperparams",
        type=str,
        help="Path to hyperparameters JSON file",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        help="Custom run ID for this training run (auto-generated if not provided)",
    )

    parser.add_argument(
        "--teacher",
        type=str,
        default=None,
        help="Path to a LoRA adapter trained on the teacher (large) base model.",
    )
    parser.add_argument(
        "--student",
        type=str,
        default=None,
        help="Path to a LoRA adapter trained on the student (small) base model.",
    )

    parser.add_argument(
        "--optimize",
        action="store_true",
        help="Run hyperparameter optimization using Optuna instead of standard training.",
    )

    parser.add_argument(
        "--trials",
        type=int,
        default=10,
        help="Number of trials for hyperparameter optimization (default: 10).",
    )
    parser.add_argument(
        "--sft-teacher",
        type=str,
        default=None,
        help="Specify the path to the SFT teacher if using a GRPO teacher.",
    )

    args = parser.parse_args()

    if not (
        args.teacher
        and args.student
    ):
        parser.error("Specify both teacher and student models.")

    # Create infrastructure config with model paths from arguments
    infrastructure = InfrastructureConfig(
        teacher_model_name=args.teacher,
        student_model_name=args.student,
        teacher_sft_model=args.sft_teacher,
    )

    # Create training config with defaults
    config = TrainingConfig()

    loaded_params = None

    # Load hyperparameters from file if provided
    if args.hyperparams:
        print(f"Loading hyperparameters from {args.hyperparams}")
        try:
            with open(args.hyperparams, 'r') as f:
                loaded_params = json.load(f)

            # Handle Optuna output format (params nested under "params")
            if "params" in loaded_params and isinstance(loaded_params["params"], dict):
                print("Detected Optuna output format, using 'params' field.")
                loaded_params = loaded_params["params"]

            # Update config
            for key, value in loaded_params.items():
                if hasattr(config, key):
                    # Handle type conversion if necessary (e.g. float to int)
                    # For now assuming types match or are compatible
                    setattr(config, key, value)
                    print(f"  Overriding {key} = {value}")
                else:
                    print(f"  Warning: Config has no attribute '{key}', ignoring.")

        except Exception as e:
            print(f"Error loading hyperparameters: {e}")
            sys.exit(1)

    # Create distillation trainer
    distiller = GKD(
        training_config=config,
        infrastructure_config=infrastructure,
        hyperparams=loaded_params,
    )

    # Run distillation or hyperparameter search
    if args.optimize:
        print(f"Starting hyperparameter optimization for {args.trials} trials...")
        run_hyperparam_search(distiller, n_trials=args.trials, run_id=args.run_id)
    else:
        print("Starting training...")
        distiller.run()


if __name__ == "__main__":
    main()
