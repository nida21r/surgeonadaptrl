"""Run VLM-conditioning comparisons from a dataset manifest and encoder checkpoints."""

from __future__ import annotations

import argparse
import json
import logging

from surgeonadaptrl.configuration import ExperimentConfig
from surgeonadaptrl.vlm_experiments import ARMS, run_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--arms", nargs="*", default=list(ARMS), choices=list(ARMS))
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = ExperimentConfig.from_yaml(arguments.config)
    report = run_comparison(config, arguments.manifest, arguments.output, seed=arguments.seed, arms=arguments.arms)
    print(json.dumps(report["results"], indent=2))
    destination = f"{arguments.output}/vlm_comparison_report.json"
    print(f"report written to {destination}")


if __name__ == "__main__":
    main()
