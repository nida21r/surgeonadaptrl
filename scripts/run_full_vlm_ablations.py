"""Run the full-VLM motion-component ablations across five seeds.

The four arms keep the vision-language representation enabled and remove one
motion-policy component at a time:

- ``full_vlm``              -- ``configs/vlm_full.yaml``
- ``full_vlm_no_adapters``  -- ``configs/vlm_ablation_no_adapters.yaml``
- ``full_vlm_no_phase``     -- ``configs/vlm_ablation_no_phase.yaml``
- ``full_vlm_no_primitives`` -- ``configs/vlm_ablation_no_primitives.yaml``

Per-seed metrics are written with columns
``arm,seed,nte,ssf,phase_acc,sim_safety,adaptation_time_min``.  ``sim_safety``
requires the AMBF environment and is left empty when unavailable.  The
adaptation time is the wall-clock duration of each seed run in minutes.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from dataclasses import replace
from pathlib import Path
from typing import Iterable, Sequence

import torch

from surgeonadaptrl.configuration import ExperimentConfig
from surgeonadaptrl.statistics import mean_standard_deviation
from surgeonadaptrl.vlm_experiments import split_manifest, train_and_evaluate

logger = logging.getLogger("surgeonadaptrl")

ARMS: tuple[str, ...] = (
    "full_vlm",
    "full_vlm_no_adapters",
    "full_vlm_no_phase",
    "full_vlm_no_primitives",
)

ARM_CONFIG_FILES: dict[str, str | None] = {
    "full_vlm": None,
    "full_vlm_no_adapters": "vlm_ablation_no_adapters.yaml",
    "full_vlm_no_phase": "vlm_ablation_no_phase.yaml",
    "full_vlm_no_primitives": "vlm_ablation_no_primitives.yaml",
}

ARM_DISABLED_COMPONENTS: dict[str, tuple[str, ...]] = {
    "full_vlm": (),
    "full_vlm_no_adapters": ("adapter_modules",),
    "full_vlm_no_phase": ("phase_conditioning",),
    "full_vlm_no_primitives": ("skill_primitives",),
}

ARM_TABLE6_LABELS: dict[str, str] = {
    "full_vlm": "SurgeonAdaptRL (full VLM)",
    "full_vlm_no_adapters": "w/o Adapters (full VLM)",
    "full_vlm_no_phase": "w/o Phase Conditioning (full VLM)",
    "full_vlm_no_primitives": "w/o Skill Primitives (full VLM)",
}

DEFAULT_SEEDS: tuple[int, ...] = (13, 21, 34, 55, 89)
PER_SEED_COLUMNS: tuple[str, ...] = (
    "arm",
    "seed",
    "nte",
    "ssf",
    "phase_acc",
    "sim_safety",
    "adaptation_time_min",
)
SUMMARISED_METRICS: tuple[str, ...] = ("nte", "ssf", "phase_acc", "adaptation_time_min")
# Table 6 reports NTE in units of 1e-2, SSF in percent, and adaptation time in minutes.
TABLE6_SCALE: dict[str, float] = {"nte": 100.0, "ssf": 100.0, "adaptation_time_min": 1.0}


class AblationError(ValueError):
    """The ablation run configuration violates the protocol contract."""


def validate_seeds(seeds: Sequence[int]) -> list[int]:
    """The full-VLM ablation matches the paper's five random seeds."""
    values = [int(seed) for seed in seeds]
    if len(values) != 5:
        raise AblationError(f"exactly five seeds are required for the ablation, received {len(values)}")
    if len(set(values)) != len(values):
        raise AblationError(f"seeds must be unique, received {values}")
    return values


def load_arm_config(arm: str, config_path: Path) -> ExperimentConfig:
    """Load an arm configuration and check that only its target component is disabled."""
    if arm not in ARM_CONFIG_FILES:
        raise AblationError(f"unknown ablation arm: {arm}")
    file_name = ARM_CONFIG_FILES[arm]
    path = config_path if file_name is None else config_path.parent / file_name
    if not path.is_file():
        raise AblationError(f"arm {arm}: configuration file not found: {path}")
    config = ExperimentConfig.from_yaml(path)
    expected_disabled = ARM_DISABLED_COMPONENTS[arm]
    disabled = tuple(config.disabled_components)
    if "vlm_conditioning" in disabled or not config.vlm.enabled:
        raise AblationError(f"arm {arm}: VLM conditioning must stay enabled (not a g=0 ablation)")
    if tuple(config.vlm.banks) != ("phase", "instrument", "action"):
        raise AblationError(f"arm {arm}: all three VLM semantic banks must stay enabled")
    if config.vlm.visual_only or config.vlm.shuffle_prompts:
        raise AblationError(f"arm {arm}: VLM conditioning must remain the full matched conditioning")
    if disabled != expected_disabled:
        raise AblationError(
            f"arm {arm}: expected disabled_components {list(expected_disabled)}, found {list(disabled)}"
        )
    if arm == "full_vlm_no_adapters" and config.policy.adapters_enabled:
        raise AblationError("arm full_vlm_no_adapters: adapter modules are still enabled")
    if arm == "full_vlm_no_phase" and config.policy.phase_conditioning_enabled:
        raise AblationError("arm full_vlm_no_phase: phase conditioning is still enabled")
    if arm == "full_vlm_no_primitives" and config.policy.primitive_conditioning_enabled:
        raise AblationError("arm full_vlm_no_primitives: skill primitives are still enabled")
    return config


def write_per_seed_csv(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(PER_SEED_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row[column] for column in PER_SEED_COLUMNS})


def _numeric(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        return None if not text else float(text)
    if isinstance(value, (int, float)):
        return float(value)
    raise AblationError(f"unsupported metric value: {value!r}")


def summarise_rows(rows: Sequence[dict]) -> dict[str, dict]:
    """Compute mean and sample SD per arm for each metric across seeds."""
    summarised: dict[str, dict] = {}
    for arm in ARMS:
        selected = [row for row in rows if row["arm"] == arm]
        if not selected:
            continue
        entry: dict[str, float | int | None] = {"n": len(selected)}
        for metric in SUMMARISED_METRICS:
            values = [_numeric(row[metric]) for row in selected]
            if any(value is None for value in values):
                raise AblationError(f"arm {arm}: missing {metric} values for some seeds")
            mean, deviation = mean_standard_deviation([float(value) for value in values if value is not None])
            entry[f"{metric}_mean"] = mean
            entry[f"{metric}_sd"] = deviation
        safety_values = [_numeric(row["sim_safety"]) for row in selected]
        if all(value is not None for value in safety_values):
            mean, deviation = mean_standard_deviation([float(value) for value in safety_values if value is not None])
            entry["sim_safety_mean"] = mean
            entry["sim_safety_sd"] = deviation
        else:
            entry["sim_safety_mean"] = None
            entry["sim_safety_sd"] = None
        entry["table6_row"] = format_table6_row(arm, entry)
        summarised[arm] = entry
    return summarised


def format_table6_row(arm: str, summary: dict) -> str:
    """Format one Table 6 lower-block row in the manuscript's units (mean +/- SD)."""

    def cell(metric: str) -> str:
        mean = summary[f"{metric}_mean"]
        deviation = summary[f"{metric}_sd"]
        if mean is None or deviation is None:
            return "--"
        scale = TABLE6_SCALE.get(metric, 1.0)
        return f"{float(mean) * scale:.1f} ± {float(deviation) * scale:.1f}"

    safety = summary.get("sim_safety_mean")
    safety_sd = summary.get("sim_safety_sd")
    safety_cell = "--"
    if safety is not None and safety_sd is not None:
        safety_cell = f"{float(safety) * 100.0:.1f} ± {float(safety_sd) * 100.0:.1f}"
    return (
        f"{ARM_TABLE6_LABELS.get(arm, arm)} | NTE {cell('nte')} | SSF {cell('ssf')} "
        f"| Sim Safety {safety_cell} | Adapt. {cell('adaptation_time_min')}"
    )


def write_summary_csv(path: Path, summary: dict[str, dict]) -> None:
    columns = [
        "arm",
        "n",
        "nte_mean",
        "nte_sd",
        "ssf_mean",
        "ssf_sd",
        "phase_acc_mean",
        "phase_acc_sd",
        "sim_safety_mean",
        "sim_safety_sd",
        "adaptation_time_min_mean",
        "adaptation_time_min_sd",
        "table6_row",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for arm, values in summary.items():
            writer.writerow({"arm": arm, **{column: values.get(column) for column in columns if column not in {"arm"}}})


def _output_base(output: str | Path) -> Path:
    path = Path(output)
    if path.suffix.lower() in {".json", ".csv"}:
        path = path.with_suffix("")
    return path


def _split_manifest(manifest: str | Path, train_path: Path, test_path: Path) -> tuple[Path, Path]:
    if not Path(manifest).is_file():
        raise AblationError(f"dataset manifest not found: {manifest}")
    try:
        return split_manifest(manifest, train_path, test_path)
    except ValueError as error:
        raise AblationError(f"cannot split dataset manifest {manifest}: {error}") from error


def run_ablations(
    config_path: str | Path,
    manifest: str | Path,
    seeds: Sequence[int],
    output: str | Path,
    arms: Sequence[str] = ARMS,
) -> dict:
    """Train and evaluate every arm for each seed and write the result files."""
    seed_values = validate_seeds(seeds)
    base_path = Path(config_path)
    if not base_path.is_file():
        raise AblationError(f"base configuration file not found: {base_path}")
    unknown_arms = [arm for arm in arms if arm not in ARMS]
    if unknown_arms:
        raise AblationError(f"unknown ablation arms: {unknown_arms}")
    configurations = {arm: load_arm_config(arm, base_path) for arm in arms}
    base = _output_base(output)
    base.parent.mkdir(parents=True, exist_ok=True)
    train_manifest, test_manifest = _split_manifest(
        manifest,
        base.parent / f"{base.name}_train_manifest.csv",
        base.parent / f"{base.name}_test_manifest.csv",
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: list[dict] = []
    per_seed_path = Path(f"{base}.csv")
    for arm in arms:
        for seed in seed_values:
            config = replace(configurations[arm], output=str(base.parent / f"{base.name}_runs" / arm))
            logger.info("running full-VLM ablation arm=%s seed=%s", arm, seed)
            started = time.perf_counter()
            metrics = train_and_evaluate(config, train_manifest, test_manifest, seed, device)
            elapsed_minutes = (time.perf_counter() - started) / 60.0
            row = {
                "arm": arm,
                "seed": seed,
                "nte": float(metrics["nte"]),
                "ssf": float(metrics["ssf"]),
                "phase_acc": float(metrics["phase_accuracy"]),
                "sim_safety": "",
                "adaptation_time_min": float(elapsed_minutes),
            }
            rows.append(row)
            write_per_seed_csv(per_seed_path, rows)
            logger.info("arm=%s seed=%s metrics=%s", arm, seed, row)
    summary = summarise_rows(rows)
    summary_path = Path(f"{base}_summary.csv")
    write_summary_csv(summary_path, summary)
    report = {
        "protocol": "Section 4.7 full-VLM motion-component ablations",
        "config": str(config_path),
        "manifest": str(manifest),
        "seeds": seed_values,
        "arms": list(arms),
        "per_seed_columns": list(PER_SEED_COLUMNS),
        "sim_safety_note": "sim_safety is left empty when the AMBF environment is unavailable",
        "table6_units": "NTE x1e-2, SSF %, Sim Safety %, Adapt. minutes",
        "rows": rows,
        "summary": summary,
        "table6_rows": {arm: values["table6_row"] for arm, values in summary.items()},
    }
    report_path = Path(f"{base}_report.json")
    with report_path.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/vlm_full.yaml", help="base VLM configuration")
    parser.add_argument("--manifest", required=True, help="dataset manifest CSV")
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(DEFAULT_SEEDS),
        help="five random seeds (default matches the paper)",
    )
    parser.add_argument(
        "--output",
        default="results/full_vlm_ablation",
        help="output prefix for the per-seed CSV, summary CSV, and JSON report",
    )
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        report = run_ablations(arguments.config, arguments.manifest, arguments.seeds, arguments.output)
    except AblationError as error:
        raise SystemExit(f"error: {error}") from error
    print("Table 6 lower block rows:")
    for arm in report["arms"]:
        print(f"  {report['table6_rows'][arm]}")
    print(f"wrote {arguments.output}.csv, {arguments.output}_summary.csv, {arguments.output}_report.json")


if __name__ == "__main__":
    main()
