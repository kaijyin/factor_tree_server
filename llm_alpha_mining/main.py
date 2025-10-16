import argparse
import json
import logging
import sys
from pathlib import Path
from datetime import datetime
from .mcts_engine import LlmMctsMiner


def setup_logging(log_dir: str = "logs", verbose: bool = False) -> None:
    """Setup logging configuration."""
    Path(log_dir).mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = Path(log_dir) / f"llm_mcts_{timestamp}.log"

    level = logging.DEBUG if verbose else logging.INFO

    # File handler with detailed format
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter(
        "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(file_formatter)

    # Console handler with simpler format
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_formatter = logging.Formatter("%(levelname)s | %(message)s")
    console_handler.setFormatter(console_formatter)

    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)

    logging.info(f"Logging to: {log_file}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LLM-Powered MCTS Alpha Mining Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Automated mining (recommended): Generate seeds automatically
  python -m llm_alpha_mining.main --mode auto --num-seeds 10 --iters-per-seed 30

  # Manual mode: Provide a specific seed
  python -m llm_alpha_mining.main --mode manual --seed "@close" --iters 50

  # Advanced automated mining with custom parameters
  python -m llm_alpha_mining.main --mode auto --num-seeds 20 --iters-per-seed 50 \
    --init-budget 5 --budget-inc 2 --output results/mining_run.json --verbose
        """,
    )

    # Mode selection
    parser.add_argument(
        "--mode",
        type=str,
        choices=["auto", "manual"],
        default="auto",
        help="Mining mode: 'auto' (generate seeds automatically) or 'manual' (provide seed)",
    )

    # Manual mode arguments
    parser.add_argument(
        "--seed",
        type=str,
        default=None,
        help="Initial formula seed (required for manual mode)",
    )

    # Automated mode arguments
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=10,
        help="Number of seeds to generate in auto mode (default: 10)",
    )
    parser.add_argument(
        "--iters-per-seed",
        type=int,
        default=30,
        help="MCTS iterations per seed in auto mode (default: 30)",
    )

    # Manual mode arguments
    parser.add_argument(
        "--iters",
        type=int,
        default=50,
        help="Maximum MCTS iterations for manual mode (default: 50)",
    )

    # Common arguments
    parser.add_argument(
        "--init-budget",
        type=int,
        default=3,
        help="Initial iteration budget (default: 3)",
    )
    parser.add_argument(
        "--budget-inc",
        type=int,
        default=1,
        help="Budget increment on breakthrough (default: 1)",
    )
    parser.add_argument(
        "--uct-c",
        type=float,
        default=1.0,
        help="UCT exploration constant (default: 1.0)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Number of top factors to return (default: 50)",
    )
    parser.add_argument(
        "--output", type=str, default=None, help="Output JSON file path (optional)"
    )
    parser.add_argument(
        "--log-dir", type=str, default="logs", help="Log directory (default: logs)"
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    # Validate arguments
    if args.mode == "manual" and args.seed is None:
        parser.error("--seed is required when --mode is 'manual'")

    # Setup logging
    setup_logging(log_dir=args.log_dir, verbose=args.verbose)

    logging.info("=" * 80)
    logging.info("LLM-Powered MCTS Alpha Mining Framework")
    logging.info("=" * 80)
    logging.info(f"Mode: {args.mode.upper()}")

    if args.mode == "manual":
        logging.info(f"Seed formula: {args.seed}")
        logging.info(f"Max iterations: {args.iters}")
    else:
        logging.info(f"Number of seeds: {args.num_seeds}")
        logging.info(f"Iterations per seed: {args.iters_per_seed}")

    logging.info(f"Initial budget: {args.init_budget}, Increment: {args.budget_inc}")
    logging.info(f"UCT constant: {args.uct_c}")
    logging.info(f"Top-K factors: {args.top_k}")
    logging.info("=" * 80)

    try:
        # Initialize miner
        miner = LlmMctsMiner(uct_c=args.uct_c)

        # Run mining based on mode
        if args.mode == "auto":
            # Automated mode: generate seeds and mine
            results = miner.mine(
                num_seeds=args.num_seeds,
                iterations_per_seed=args.iters_per_seed,
                init_budget=args.init_budget,
                budget_inc=args.budget_inc,
                top_k=args.top_k,
            )
            config = {
                "mode": "auto",
                "num_seeds": args.num_seeds,
                "iterations_per_seed": args.iters_per_seed,
                "init_budget": args.init_budget,
                "budget_inc": args.budget_inc,
                "uct_c": args.uct_c,
                "top_k": args.top_k,
            }
        else:
            # Manual mode: use provided seed
            results = miner.search(
                seed=args.seed,
                iterations=args.iters,
                init_budget=args.init_budget,
                budget_inc=args.budget_inc,
            )
            config = {
                "mode": "manual",
                "seed": args.seed,
                "iterations": args.iters,
                "init_budget": args.init_budget,
                "budget_inc": args.budget_inc,
                "uct_c": args.uct_c,
            }

        # Output results
        output_data = {
            "config": config,
            "results": results,
            "summary": {
                "total_formulas": len(results),
                "best_score": results[0]["score"] if results else 0.0,
                "best_formula": results[0]["formula"] if results else None,
            },
        }

        json_output = json.dumps(output_data, ensure_ascii=False, indent=2)

        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json_output, encoding="utf-8")
            logging.info(f"Results saved to: {output_path}")
        else:
            print("\n" + "=" * 80)
            print("RESULTS")
            print("=" * 80)
            print(json_output)

        # Print summary
        logging.info("=" * 80)
        logging.info("SEARCH SUMMARY")
        logging.info("=" * 80)
        logging.info(f"Total formulas evaluated: {len(results)}")
        if results:
            logging.info(f"Best score: {results[0]['score']:.4f}")
            logging.info(f"Best formula: {results[0]['formula']}")
            logging.info(f"  - IC: {results[0].get('ic', 0):.4f}")
            logging.info(f"  - ICIR: {results[0].get('icir', 0):.4f}")
            logging.info(
                f"  - Long-Short Mean: {results[0].get('long_short_mean', 0):.4f}"
            )
        logging.info("=" * 80)

    except Exception as e:
        logging.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
