"""Inter-annotator reliability for the ten-class surgical phase labels.

Reads two independent annotation CSVs (``video,frame,phase``), validates both
files, aligns them on ``(video, frame)`` and reports percentage agreement and
Cohen's kappa for ten phase classes, both overall and per video.  The reported
numbers fill the phase-label reliability placeholders in Section 3.4 and answer
Reviewer 1 comment 8.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Sequence

from surgeonadaptrl.vlm import PHASE_TERMS

REQUIRED_COLUMNS: tuple[str, str, str] = ("video", "frame", "phase")


class AnnotationError(ValueError):
    """An annotation file violates the reliability-check input contract."""


def load_annotations(path: Path) -> dict[tuple[str, int], str]:
    """Validate and load one annotation CSV keyed by ``(video, frame)``."""
    if not path.is_file():
        raise AnnotationError(f"annotation file not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    if not rows:
        raise AnnotationError(f"{path}: file is empty")
    header = tuple(cell.strip() for cell in rows[0])
    if header != REQUIRED_COLUMNS:
        raise AnnotationError(f"{path}: header must be {list(REQUIRED_COLUMNS)}, found {list(header)}")
    allowed = set(PHASE_TERMS)
    annotations: dict[tuple[str, int], str] = {}
    for line_number, row in enumerate(rows[1:], start=2):
        if not row or all(not cell.strip() for cell in row):
            continue
        if len(row) != len(REQUIRED_COLUMNS):
            raise AnnotationError(f"{path}:{line_number}: expected {len(REQUIRED_COLUMNS)} fields, found {len(row)}")
        video, frame_raw, phase = (cell.strip() for cell in row)
        if not video or not frame_raw or not phase:
            raise AnnotationError(f"{path}:{line_number}: missing value in annotation row")
        try:
            frame = int(frame_raw)
        except ValueError as error:
            raise AnnotationError(f"{path}:{line_number}: frame must be an integer, found {frame_raw!r}") from error
        if frame < 0:
            raise AnnotationError(f"{path}:{line_number}: frame must be non-negative, found {frame}")
        if phase not in allowed:
            raise AnnotationError(f"{path}:{line_number}: unknown phase {phase!r}; expected one of {list(PHASE_TERMS)}")
        key = (video, frame)
        if key in annotations:
            raise AnnotationError(f"{path}:{line_number}: duplicate annotation key {key}")
        annotations[key] = phase
    if not annotations:
        raise AnnotationError(f"{path}: no annotation rows found")
    return annotations


def cohen_kappa(first: Sequence[str], second: Sequence[str]) -> tuple[float, float]:
    """Return percentage agreement and ten-class Cohen's kappa for aligned labels."""
    if len(first) != len(second) or len(first) == 0:
        raise AnnotationError("aligned labels must be nonempty and of equal length")
    index = {name: position for position, name in enumerate(PHASE_TERMS)}
    count = len(PHASE_TERMS)
    table = [[0] * count for _ in range(count)]
    for left, right in zip(first, second):
        table[index[left]][index[right]] += 1
    total = len(first)
    observed = sum(table[position][position] for position in range(count)) / total
    row_totals = [sum(row) / total for row in table]
    column_totals = [sum(table[row][column] for row in range(count)) / total for column in range(count)]
    expected = sum(row_totals[position] * column_totals[position] for position in range(count))
    if abs(1.0 - expected) < 1e-12:
        kappa = 1.0 if abs(1.0 - observed) < 1e-12 else 0.0
    else:
        kappa = (observed - expected) / (1.0 - expected)
    return 100.0 * observed, kappa


def compare_annotations(
    first: dict[tuple[str, int], str],
    second: dict[tuple[str, int], str],
) -> dict:
    """Align two annotations on common keys and compute reliability statistics."""
    first_keys = set(first)
    second_keys = set(second)
    common = sorted(first_keys & second_keys)
    if not common:
        raise AnnotationError("annotator files share no (video, frame) keys")
    first_labels = [first[key] for key in common]
    second_labels = [second[key] for key in common]
    overall_agreement, overall_kappa = cohen_kappa(first_labels, second_labels)
    grouped: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for key in common:
        grouped[key[0]].append((first[key], second[key]))
    per_video: dict[str, dict[str, float | int]] = {}
    for video in sorted(grouped):
        pairs = grouped[video]
        agreement, kappa = cohen_kappa([pair[0] for pair in pairs], [pair[1] for pair in pairs])
        per_video[video] = {"n": len(pairs), "agreement": agreement, "kappa": kappa}
    return {
        "common_frames": len(common),
        "annotator_a_only_frames": len(first_keys - second_keys),
        "annotator_b_only_frames": len(second_keys - first_keys),
        "overall": {"n": len(common), "agreement": overall_agreement, "kappa": overall_kappa},
        "per_video": per_video,
    }


def _output_base(output: str | Path) -> Path:
    path = Path(output)
    if path.suffix.lower() in {".json", ".csv"}:
        path = path.with_suffix("")
    return path


def write_reports(report: dict, output: str | Path) -> tuple[Path, Path]:
    """Write the JSON report and the ``set,agreement,kappa,n`` CSV table."""
    base = _output_base(output)
    base.parent.mkdir(parents=True, exist_ok=True)
    json_path = Path(f"{base}.json")
    csv_path = Path(f"{base}.csv")
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    rows = [("overall", report["overall"]["agreement"], report["overall"]["kappa"], report["overall"]["n"])]
    rows.extend(
        (video, values["agreement"], values["kappa"], values["n"]) for video, values in report["per_video"].items()
    )
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("set", "agreement", "kappa", "n"))
        writer.writerows(rows)
    return json_path, csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotator-a", required=True, help="CSV with video,frame,phase for annotator A")
    parser.add_argument("--annotator-b", required=True, help="CSV with video,frame,phase for annotator B")
    parser.add_argument(
        "--output",
        default="results/phase_annotation_reliability",
        help="output prefix for the .json and .csv reports",
    )
    arguments = parser.parse_args()
    try:
        first = load_annotations(Path(arguments.annotator_a))
        second = load_annotations(Path(arguments.annotator_b))
        statistics = compare_annotations(first, second)
    except AnnotationError as error:
        raise SystemExit(f"error: {error}") from error
    report = {
        "annotator_a": str(arguments.annotator_a),
        "annotator_b": str(arguments.annotator_b),
        "phase_taxonomy": list(PHASE_TERMS),
        **statistics,
    }
    json_path, csv_path = write_reports(report, arguments.output)
    overall = report["overall"]
    print(
        f"common annotated frames: {report['common_frames']} "
        f"(A-only {report['annotator_a_only_frames']}, B-only {report['annotator_b_only_frames']})"
    )
    print(f"overall: agreement {overall['agreement']:.1f}% | Cohen's kappa {overall['kappa']:.2f} | n={overall['n']}")
    print("per video:")
    for video, values in report["per_video"].items():
        print(f"  {video}: agreement {values['agreement']:.1f}% | kappa {values['kappa']:.2f} | n={values['n']}")
    print(f"Section 3.4 placeholders: agreement [{overall['agreement']:.1f}]%, " f"kappa [{overall['kappa']:.2f}]")
    print(f"wrote {json_path} and {csv_path}")


if __name__ == "__main__":
    main()
