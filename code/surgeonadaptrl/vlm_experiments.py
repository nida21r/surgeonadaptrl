"""Matched VLM-conditioning comparisons on video-level dataset partitions."""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from .configuration import ExperimentConfig
from .data import SurgicalSequenceDataset
from .evaluation import paired_continuous
from .policy import SurgeonAdaptRL
from .runtime import DistributedContext, set_seed
from .training import (
    BasePolicyTrainer,
    decoder_seed,
    expected_displacements,
    move_batch,
    primitive_seed,
)
from .style import SurgeonStyleFidelity

logger = logging.getLogger("surgeonadaptrl")

ARMS: tuple[str, ...] = ("g0", "visual_only", "matched", "shuffled", "phase_only")


def arm_config(base: ExperimentConfig, arm: str) -> ExperimentConfig:
    """Build the per-arm configuration from the shared base configuration."""
    vlm = replace(
        base.vlm,
        enabled=True,
        banks=("phase", "instrument", "action"),
        visual_only=False,
        shuffle_prompts=False,
    )
    if arm == "g0":
        vlm = replace(vlm, enabled=False)
    elif arm == "visual_only":
        vlm = replace(vlm, visual_only=True)
    elif arm == "shuffled":
        vlm = replace(vlm, shuffle_prompts=True)
    elif arm == "phase_only":
        vlm = replace(vlm, banks=("phase",))
    elif arm != "matched":
        raise ValueError(f"unknown arm: {arm}")
    return replace(base, vlm=vlm, variant=f"vlm_{arm}")


def split_manifest(manifest: str | Path, train_path: Path, test_path: Path, fraction: float = 0.8) -> tuple[Path, Path]:
    """Video-level split with disjoint test videos (Section 4.2 protocol)."""
    videos: dict[str, list[dict[str, str]]] = {}
    with Path(manifest).open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        videos.setdefault(row["video"], []).append(row)
    names = sorted(videos)
    cut = max(1, int(round(fraction * len(names))))
    train_videos, test_videos = set(names[:cut]), set(names[cut:])
    if not test_videos:
        raise ValueError("test split is empty; provide more videos in the manifest")
    for destination, selected in ((train_path, train_videos), (test_path, test_videos)):
        with destination.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            for video in sorted(selected):
                writer.writerows(videos[video])
    return train_path, test_path


@torch.no_grad()
def evaluate(model: SurgeonAdaptRL, loader: DataLoader, config: ExperimentConfig, device: torch.device) -> dict[str, float]:
    """Trajectory error (NTE), Surgeon Style Fidelity, and phase accuracy."""
    model.eval()
    errors: list[float] = []
    style_scores: list[float] = []
    phase_correct = 0
    phase_total = 0
    style = SurgeonStyleFidelity(config.style)
    for batch in loader:
        values = move_batch(batch, device)
        horizon = values["future"].size(1)
        output = model(
            values["frames"],
            values["positions"],
            values["phases"],
            primitive_seed(values["phases"]),
            decoder_seed(values["positions"], horizon),
        )
        displacement = expected_displacements(output, config.policy.displacement_min, config.policy.displacement_max)
        predicted = values["positions"][:, -1:] + torch.cumsum(displacement, dim=1)
        errors.extend(torch.linalg.vector_norm(predicted - values["future"], dim=-1).mean(dim=-1).tolist())
        for index in range(predicted.size(0)):
            style_scores.append(float(style.compare(predicted[index], values["future"][index], output.phase_logits[index].argmax(dim=-1), values["future_phases"][index]).total))
        phase_correct += int((output.phase_logits.argmax(dim=-1) == values["future_phases"]).sum())
        phase_total += values["future_phases"].numel()
    return {
        "nte": float(np.mean(errors)),
        "nte_std": float(np.std(errors, ddof=1)) if len(errors) > 1 else 0.0,
        "ssf": float(np.mean(style_scores)) if style_scores else 0.0,
        "phase_accuracy": phase_correct / max(phase_total, 1),
    }


def train_and_evaluate(
    config: ExperimentConfig,
    train_manifest: Path,
    test_manifest: Path,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    """Train one arm under the shared budget and evaluate on held-out videos."""
    set_seed(seed)
    model = SurgeonAdaptRL(config.policy, config.data.phases, vlm=config.vlm).to(device)
    context = DistributedContext(rank=0, local_rank=0, world_size=1, device=device)
    loader = DataLoader(
        SurgicalSequenceDataset(
            train_manifest,
            config.data.image_height,
            config.data.image_width,
            config.data.window,
            config.data.horizon,
            config.data.stride,
        ),
        batch_size=config.train.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=len(list(SurgicalSequenceDataset(
            train_manifest,
            config.data.image_height,
            config.data.image_width,
            config.data.window,
            config.data.horizon,
            config.data.stride,
        ))) >= config.train.batch_size,
    )
    trainer = BasePolicyTrainer(model, config, context)
    trainer.train(loader, seed)
    test_loader = DataLoader(
        SurgicalSequenceDataset(
            test_manifest,
            config.data.image_height,
            config.data.image_width,
            config.data.window,
            config.data.horizon,
            config.data.stride,
        ),
        batch_size=config.train.batch_size,
        shuffle=False,
        num_workers=0,
    )
    return evaluate(model, test_loader, config, device)


def run_comparison(
    base: ExperimentConfig,
    manifest: str | Path,
    output: str | Path,
    seed: int = 13,
    arms: Sequence[str] = ARMS,
) -> dict:
    """Run the Section 4.2 protocol and write a JSON report with paired tests."""
    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=True)
    train_manifest, test_manifest = split_manifest(manifest, output_path / "train_manifest.csv", output_path / "test_manifest.csv")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results: dict[str, dict[str, float]] = {}
    for arm in arms:
        config = arm_config(base, arm)
        logger.info("running VLM comparison arm=%s", arm)
        results[arm] = train_and_evaluate(config, train_manifest, test_manifest, seed, device)
        logger.info("arm=%s metrics=%s", arm, results[arm])
    report: dict = {
        "protocol": "Section 4.2 VLM-conditioning comparison",
        "seed": seed,
        "encoder_backend": base.vlm.backend,
        "results": results,
    }
    if "g0" in results:
        comparisons = {}
        for arm in arms:
            if arm == "g0":
                continue
            comparisons[arm] = {
                "nte_delta": results[arm]["nte"] - results["g0"]["nte"],
                "phase_accuracy_delta": results[arm]["phase_accuracy"] - results["g0"]["phase_accuracy"],
            }
        report["contrasts_vs_g0"] = comparisons
    if len(arms) > 2:
        report["bonferroni_note"] = "Run run_comparison over >=3 seeds and call paired_statistics for inferential tests."
    with (output_path / "vlm_comparison_report.json").open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    return report


def paired_statistics(
    per_seed: dict[str, dict[str, list[float]]],
    reference: str = "g0",
    comparisons: int | None = None,
) -> dict[str, dict[str, dict[str, float]]]:
    """Paired t-tests with Bonferroni correction across seeds (Section 3.10)."""
    arms = [arm for arm in per_seed if arm != reference]
    total = comparisons or len(arms)
    output: dict[str, dict[str, dict[str, float]]] = {}
    for metric in ("nte", "ssf", "phase_accuracy"):
        reference_values = np.asarray(per_seed[reference][metric], dtype=float)
        for arm in arms:
            candidate = np.asarray(per_seed[arm][metric], dtype=float)
            result = paired_continuous(candidate, reference_values, total)
            output.setdefault(arm, {})[metric] = {
                "mean": result.mean,
                "standard_deviation": result.standard_deviation,
                "confidence_lower": result.confidence_lower,
                "confidence_upper": result.confidence_upper,
                "p_value": result.p_value,
                "corrected_p_value": result.corrected_p_value,
            }
    return output
