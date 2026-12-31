"""Summarise recorded adaptation times into mean +/- sample SD per method.

Reads a timing log with columns ``method,seed,adaptation_time_min``, validates
it and writes the Table 1 ``Adapt. Time`` cells for the previously unreported
methods (Diffusion Policy, ACT, IQL, and Diffusion Policy (fine-tuned)),
answering Reviewer 1 comment 9.  Timing rows for methods outside this list are
summarised without changing their values.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from surgeonadaptrl.statistics import StatisticalError, mean_standard_deviation

REQUIRED_COLUMNS: tuple[str, str, str] = ("method", "seed", "adaptation_time_min")
REQUIRED_METHODS: tuple[str, ...] = (
    "Diffusion Policy",
    "ACT",
    "IQL",
    "Diffusion Policy (fine-tuned)",
)


class TimingError(ValueError):
    """An adaptation-time log violates the summarisation input contract."""


def load_timings(path: Path) -> dict[str, list[tuple[int, float]]]:
    """Validate the timing CSV and group values by method in first-appearance order."""
    if not path.is_file():
        raise TimingError(f"timing file not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    if not rows:
        raise TimingError(f"{path}: file is empty")
    header = tuple(cell.strip() for cell in rows[0])
    if header != REQUIRED_COLUMNS:
        raise TimingError(f"{path}: header must be {list(REQUIRED_COLUMNS)}, found {list(header)}")
    grouped: dict[str, list[tuple[int, float]]] = {}
    seen: set[tuple[str, int]] = set()
    for line_number, row in enumerate(rows[1:], start=2):
        if not row or all(not cell.strip() for cell in row):
            continue
        if len(row) != len(REQUIRED_COLUMNS):
            raise TimingError(f"{path}:{line_number}: expected {len(REQUIRED_COLUMNS)} fields, found {len(row)}")
        method, seed_raw, minutes_raw = (cell.strip() for cell in row)
        if not method or not seed_raw or not minutes_raw:
            raise TimingError(f"{path}:{line_number}: missing value in timing row")
        try:
            seed = int(seed_raw)
        except ValueError as error:
            raise TimingError(f"{path}:{line_number}: seed must be an integer, found {seed_raw!r}") from error
        try:
            minutes = float(minutes_raw)
        except ValueError as error:
            raise TimingError(
                f"{path}:{line_number}: adaptation_time_min must be numeric, found {minutes_raw!r}"
            ) from error
        if not math.isfinite(minutes) or minutes < 0:
            raise TimingError(
                f"{path}:{line_number}: adaptation_time_min must be finite and non-negative, found {minutes_raw!r}"
            )
        key = (method, seed)
        if key in seen:
            raise TimingError(f"{path}:{line_number}: duplicate (method, seed) key {key}")
        seen.add(key)
        grouped.setdefault(method, []).append((seed, minutes))
    if not grouped:
        raise TimingError(f"{path}: no timing rows found")
    missing = [method for method in REQUIRED_METHODS if method not in grouped]
    if missing:
        raise TimingError(f"{path}: timing log does not cover required methods: {missing}")
    return grouped


def summarize_timings(grouped: dict[str, list[tuple[int, float]]]) -> dict[str, dict]:
    """Compute n, mean, sample SD, and the Table 1 cell for every method."""
    summary: dict[str, dict] = {}
    for method, records in grouped.items():
        values = [minutes for _, minutes in records]
        try:
            mean, deviation = mean_standard_deviation(values)
        except StatisticalError as error:
            raise TimingError(f"method {method!r}: {error}") from error
        summary[method] = {
            "n": len(values),
            "mean_min": mean,
            "sd_min": deviation,
            "table1_cell": f"{mean:.1f} \u00b1 {deviation:.1f}",
        }
    return summary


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
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("method", "n", "mean_min", "sd_min", "table1_cell"))
        for method, values in report["methods"].items():
            writer.writerow((method, values["n"], values["mean_min"], values["sd_min"], values["table1_cell"]))
    return json_path, csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default="results/adaptation_time.csv",
        help="timing CSV with columns method,seed,adaptation_time_min",
    )
    parser.add_argument(
        "--output",
        default="results/adaptation_time_summary",
        help="output prefix for the .csv and .json summaries",
    )
    arguments = parser.parse_args()
    try:
        grouped = load_timings(Path(arguments.input))
        summary = summarize_timings(grouped)
    except TimingError as error:
        raise SystemExit(f"error: {error}") from error
    report = {
        "input": str(arguments.input),
        "required_methods": list(REQUIRED_METHODS),
        "methods": summary,
    }
    json_path, csv_path = write_reports(report, arguments.output)
    print("Table 1 Adapt. Time cells (mean \u00b1 sample SD, minutes):")
    for method in REQUIRED_METHODS:
        print(f"  {method}: {summary[method]['table1_cell']} (n={summary[method]['n']})")
    other_methods = [method for method in summary if method not in REQUIRED_METHODS]
    if other_methods:
        print("other methods retained without modification:")
        for method in other_methods:
            print(f"  {method}: {summary[method]['table1_cell']} (n={summary[method]['n']})")
    print(f"wrote {json_path} and {csv_path}")


if __name__ == "__main__":
    main()
