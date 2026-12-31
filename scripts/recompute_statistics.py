"""Recompute paired t-tests, Bonferroni-adjusted p-values, and 95% CIs.

Reads per-seed outcomes with columns ``seed,condition,value`` and reuses
``surgeonadaptrl.statistics`` to report the Section 4.6 inferential values
(Bonferroni-corrected p-values and 95% confidence intervals), answering
Reviewer 1 comment 10.  The comparisons form one pre-specified Bonferroni
family of three paired tests.  The per-seed outcomes are continuous metrics;
McNemar tests apply only to categorical outcomes and are not part of this
input schema.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

from surgeonadaptrl.statistics import (
    StatisticalError,
    bonferroni_all,
    summarize_paired,
)

REQUIRED_COLUMNS: tuple[str, str, str] = ("seed", "condition", "value")
ALPHA = 0.05
CONFIDENCE = 0.95
RESAMPLES = 10000
BOOTSTRAP_SEED = 13


@dataclass(frozen=True)
class Comparison:
    """One paired contrast: candidate minus reference across the same seeds."""

    name: str
    candidate: str
    reference: str
    paper_location: str


COMPARISONS: tuple[Comparison, ...] = (
    Comparison(
        "full_vlm_vs_motion_reference_ssf_50clips",
        candidate="full_vlm_ssf",
        reference="motion_reference_ssf",
        paper_location="Section 4.6, 50-clip SSF contrast",
    ),
    Comparison(
        "full_vlm_vs_motion_reference_ssf_5clips",
        candidate="full_vlm_ssf_5clips",
        reference="motion_reference_ssf_5clips",
        paper_location="Section 4.6, 5-clip SSF contrast",
    ),
    Comparison(
        "heldout_target_vs_swapped_adapter_kinematic_ssf",
        candidate="heldout_target_adapter_kinematic_ssf",
        reference="heldout_adapter_swap_kinematic_ssf",
        paper_location="Section 4.6, leave-one-surgeon-out adapter-swap contrast",
    ),
)

REQUIRED_CONDITIONS: tuple[str, ...] = tuple(
    condition for comparison in COMPARISONS for condition in (comparison.candidate, comparison.reference)
)


class StatisticsInputError(ValueError):
    """Per-seed inputs violate the paired evaluation protocol."""


def load_per_seed(path: Path) -> dict[str, dict[int, float]]:
    """Validate the per-seed CSV and return ``condition -> {seed: value}``."""
    if not path.is_file():
        raise StatisticsInputError(f"per-seed results file not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    if not rows:
        raise StatisticsInputError(f"{path}: file is empty")
    header = [cell.strip() for cell in rows[0]]
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in header]
    if missing_columns:
        raise StatisticsInputError(f"{path}: missing required columns {missing_columns}")
    seed_index = header.index("seed")
    condition_index = header.index("condition")
    value_index = header.index("value")
    values: dict[str, dict[int, float]] = {}
    for line_number, row in enumerate(rows[1:], start=2):
        if not row or all(not cell.strip() for cell in row):
            continue
        if max(seed_index, condition_index, value_index) >= len(row):
            raise StatisticsInputError(f"{path}:{line_number}: missing value in per-seed row")
        seed_raw = row[seed_index].strip()
        condition = row[condition_index].strip()
        value_raw = row[value_index].strip()
        if not seed_raw or not condition or not value_raw:
            raise StatisticsInputError(f"{path}:{line_number}: missing value in per-seed row")
        try:
            seed = int(seed_raw)
        except ValueError as error:
            raise StatisticsInputError(f"{path}:{line_number}: seed must be an integer, found {seed_raw!r}") from error
        try:
            value = float(value_raw)
        except ValueError as error:
            raise StatisticsInputError(f"{path}:{line_number}: value must be numeric, found {value_raw!r}") from error
        if not math.isfinite(value):
            raise StatisticsInputError(f"{path}:{line_number}: value must be finite, found {value_raw!r}")
        condition_values = values.setdefault(condition, {})
        if seed in condition_values:
            raise StatisticsInputError(f"{path}:{line_number}: duplicate (condition, seed) key {(condition, seed)}")
        condition_values[seed] = value
    if not values:
        raise StatisticsInputError(f"{path}: no per-seed rows found")
    return values


def validate_pairing(values: dict[str, dict[int, float]]) -> list[int]:
    """Verify every required condition exists and all conditions share the same seeds."""
    missing = [condition for condition in REQUIRED_CONDITIONS if condition not in values]
    if missing:
        raise StatisticsInputError(f"per-seed results do not cover required conditions: {missing}")
    condition_seeds = {condition: set(values[condition]) for condition in REQUIRED_CONDITIONS}
    reference_condition, reference_seeds = next(iter(condition_seeds.items()))
    for condition, seeds in condition_seeds.items():
        if seeds != reference_seeds:
            missing_from_condition = sorted(reference_seeds - seeds)
            extra_in_condition = sorted(seeds - reference_seeds)
            raise StatisticsInputError(
                f"seed pairing is incomplete for {condition!r} relative to {reference_condition!r}: "
                f"missing seeds {missing_from_condition}, unexpected seeds {extra_in_condition}"
            )
    if len(reference_seeds) < 2:
        raise StatisticsInputError("paired testing requires at least two paired seeds")
    return sorted(reference_seeds)


def compute_comparisons(values: dict[str, dict[int, float]]) -> tuple[list[dict], list[int]]:
    """Compute all pre-specified paired contrasts with one Bonferroni family."""
    seeds = validate_pairing(values)
    family_size = len(COMPARISONS)
    raw_results: list[tuple[Comparison, dict]] = []
    for comparison in COMPARISONS:
        candidate = [values[comparison.candidate][seed] for seed in seeds]
        reference = [values[comparison.reference][seed] for seed in seeds]
        try:
            summary = summarize_paired(
                candidate,
                reference,
                comparisons=1,
                confidence=CONFIDENCE,
                resamples=RESAMPLES,
                seed=BOOTSTRAP_SEED,
            )
        except StatisticalError as error:
            raise StatisticsInputError(f"comparison {comparison.name}: {error}") from error
        raw_results.append(
            (
                comparison,
                {
                    "comparison": comparison.name,
                    "candidate_condition": comparison.candidate,
                    "reference_condition": comparison.reference,
                    "paper_location": comparison.paper_location,
                    "n": summary.test.sample_size,
                    "candidate_mean": summary.first_mean,
                    "reference_mean": summary.second_mean,
                    "mean_difference": summary.difference.estimate,
                    "ci_lower": summary.difference.lower,
                    "ci_upper": summary.difference.upper,
                    "confidence": summary.difference.confidence,
                    "statistic": summary.test.statistic,
                    "p_value": summary.test.p_value,
                    "comparisons": family_size,
                    "alpha": ALPHA,
                },
            )
        )
    adjusted = bonferroni_all([row["p_value"] for _, row in raw_results])
    output: list[dict] = []
    for (_, row), adjusted_p in zip(raw_results, adjusted):
        row["adjusted_p_value"] = float(adjusted_p)
        row["significant"] = bool(adjusted_p < ALPHA)
        output.append(row)
    return output, seeds


def _output_base(output: str | Path) -> Path:
    path = Path(output)
    if path.suffix.lower() in {".json", ".csv"}:
        path = path.with_suffix("")
    return path


def write_reports(report: dict, output: str | Path) -> tuple[Path, Path]:
    base = _output_base(output)
    base.parent.mkdir(parents=True, exist_ok=True)
    json_path = Path(f"{base}.json")
    csv_path = Path(f"{base}.csv")
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    columns = (
        "comparison",
        "candidate_condition",
        "reference_condition",
        "paper_location",
        "n",
        "candidate_mean",
        "reference_mean",
        "mean_difference",
        "ci_lower",
        "ci_upper",
        "confidence",
        "statistic",
        "p_value",
        "adjusted_p_value",
        "comparisons",
        "alpha",
        "significant",
    )
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for name, row in report["results"].items():
            writer.writerow({column: row[column] for column in columns})
    return json_path, csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default="results/per_seed_results.csv",
        help="per-seed CSV with columns seed,condition,value",
    )
    parser.add_argument(
        "--output",
        default="results/statistical_tests",
        help="output prefix for the .csv and .json reports",
    )
    arguments = parser.parse_args()
    try:
        values = load_per_seed(Path(arguments.input))
        rows, seeds = compute_comparisons(values)
    except StatisticsInputError as error:
        raise SystemExit(f"error: {error}") from error
    report = {
        "input": str(arguments.input),
        "family": {
            "bonferroni_comparisons": len(COMPARISONS),
            "alpha": ALPHA,
            "names": [comparison.name for comparison in COMPARISONS],
        },
        "paired_seeds": seeds,
        "paired_t_test": "two-sided paired t-test across paired seeds",
        "interval_estimate": "paired bootstrap 95% confidence interval of the mean difference",
        "bootstrap_resamples": RESAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "results": {row["comparison"]: row for row in rows},
    }
    json_path, csv_path = write_reports(report, arguments.output)
    print(f"Bonferroni family: {len(COMPARISONS)} paired t-tests (alpha={ALPHA}), " f"paired seeds: {seeds}")
    for row in rows:
        print(
            f"{row['comparison']}: mean difference {row['mean_difference']:.2f} "
            f"| raw p={row['p_value']:.3f} | Bonferroni-adjusted p={row['adjusted_p_value']:.4f} "
            f"| 95% CI [{row['ci_lower']:.2f}, {row['ci_upper']:.2f}] "
            f"| n={row['n']} | significant={row['significant']}"
        )
    print(f"wrote {json_path} and {csv_path}")


if __name__ == "__main__":
    main()
