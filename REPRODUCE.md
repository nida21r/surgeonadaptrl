# Reproducing the SurgeonAdaptRL results

This document describes the environment, data inputs, and command sequence needed to regenerate the metrics and statistics reported in the manuscript and the reviewer response for Reviewer 3. All commands are run from the repository root with `PYTHONPATH=code`.

## Environment

- Python 3.10, PyTorch 2.0.1, torchvision 0.15.2, CUDA 11.7 (`environment.yml`, `requirements.txt`, `pyproject.toml`).
- Training configuration: 4x NVIDIA A100 80GB GPUs with the batch, optimizer, and schedule settings in `configs/main.yaml` and `configs/vlm_full.yaml`.
- A container image can be built with `docker build -t surgeonadaptrl:cuda117 .`.

## Data inputs

- **CATARACTS**: use the official 25/25 split manifest with columns `image,video,surgeon,frame,phase,x,y,instrument` (place it at `data/manifest.csv`). The manifest defines the primary video cohort and the trajectory/phase labels.
- **Cataract-1K**: use the 56-video phase-annotated subset manifest (see `configs/cataract_1k.yaml`), supplied separately from the dataset repository.
- **Independent phase annotations**: two CSVs, one per annotator, each with columns `video,frame,phase` and the ten-class phase vocabulary from `surgeonadaptrl.vlm.PHASE_TERMS` (`data/phase_annotator_a.csv` and `data/phase_annotator_b.csv`).
- **Per-seed outcomes for statistical tests**: `results/per_seed_results.csv` with columns `seed,condition,value` (the condition names are the VLM/few-shot/adapter-swap conditions defined in `scripts/recompute_statistics.py`).
- **Adaptation timing log**: `results/adaptation_time.csv` with columns `method,seed,adaptation_time_min`. The four previously unreported methods are `Diffusion Policy`, `ACT`, `IQL`, and `Diffusion Policy (fine-tuned)`; timings for other methods already reported in Table 1 are retained unchanged.

The CSV files under `results/` are header-only templates in this repository. Populate them with the real logs and measurements before running the aggregation scripts. Do not overwrite existing method values with placeholder entries.

## Vision-language checkpoints

VLM conditioning uses frozen paired visual and text encoders exported to TorchScript:

- `configs/vlm_full.yaml` points to `checkpoints/vlm_visual.pt` and `checkpoints/vlm_text.pt` with `embedding_dim: 128`.
- Visual export: RGB tensor `(N, 3, H, W)` in `[0, 1]` -> embeddings `(N, 128)`.
- Text export: list of prompt strings -> embeddings `(N, 128)`.
- Both exports share the same aligned embedding space and include their own preprocessing/tokenization. The encoders stay frozen; only the shared projection and scalar gate are trainable.

## Command sequence

Run each of the five seeds for the VLM comparison and keep the per-seed reports:

```bash
for seed in 13 29 47 71 101; do
  PYTHONPATH=code python scripts/run_vlm_comparison.py \
    --config configs/vlm_full.yaml \
    --manifest data/manifest.csv \
    --seed "$seed" \
    --output "runs/vlm_comparison/seed_${seed}"
done
```

This produces the inputs for Tables 1-3 and Table 5 (`vlm_comparison_report.json` per seed).

Summarise the recorded adaptation times for Table 1 (replaces the `NR` entries for Diffusion Policy, ACT, IQL, and Diffusion Policy (fine-tuned)):

```bash
PYTHONPATH=code python scripts/summarize_adaptation_time.py \
  --input results/adaptation_time.csv \
  --output results/adaptation_time_summary
```

Recompute the paired t-tests, Bonferroni-adjusted p-values, and 95% confidence intervals for Section 4.6 / the response:

```bash
PYTHONPATH=code python scripts/recompute_statistics.py \
  --input results/per_seed_results.csv \
  --output results/statistical_tests
```

The script uses one Bonferroni family of three paired comparisons: full VLM vs motion-reference SSF at 50 clips, full VLM vs motion-reference SSF at 5 clips, and target adapter vs swapped adapter kinematic SSF. It reuses `paired_t_test`, `summarize_paired`, and `bonferroni_all` from `code/surgeonadaptrl/statistics.py`; McNemar tests are reserved for categorical metrics and are not part of this continuous per-seed schema.

Compute inter-annotator phase-label reliability for Section 3.4:

```bash
PYTHONPATH=code python scripts/check_phase_annotations.py \
  --annotator-a data/phase_annotator_a.csv \
  --annotator-b data/phase_annotator_b.csv \
  --output results/phase_annotation_reliability
```

Run the full-VLM motion-component ablations for Table 6's lower block:

```bash
PYTHONPATH=code python scripts/run_full_vlm_ablations.py \
  --config configs/vlm_full.yaml \
  --manifest data/manifest.csv \
  --seeds 13 29 47 71 101 \
  --output results/full_vlm_ablation
```

The ablation arms are `full_vlm` (`configs/vlm_full.yaml`), `full_vlm_no_adapters` (`configs/vlm_ablation_no_adapters.yaml`), `full_vlm_no_phase` (`configs/vlm_ablation_no_phase.yaml`), and `full_vlm_no_primitives` (`configs/vlm_ablation_no_primitives.yaml`). All three VLM ablation configs inherit `vlm_full.yaml`, keep the VLM conditioning enabled, and disable only the named motion-policy component. `sim_safety` requires the AMBF simulator environment; when it is unavailable the column is left empty and the corresponding Table 6 cell is printed as `--`.

## Output files

| File | Contents |
| --- | --- |
| `results/per_seed_results.csv` | Input/template: `seed,condition,value` |
| `results/adaptation_time.csv` | Input/template: `method,seed,adaptation_time_min` |
| `results/adaptation_time_summary.csv` / `.json` | Per-method `n`, mean, sample SD, and `xx.x ± x.x` Table 1 cell |
| `results/statistical_tests.csv` / `.json` | Raw and Bonferroni-adjusted p-values, mean differences, 95% CIs, test statistics, family size |
| `results/phase_annotation_reliability.csv` / `.json` | Overall and per-video agreement (%) and ten-class Cohen's kappa with `n` |
| `results/phase_annotation_agreement.csv` | Template with the same `set,agreement,kappa,n` columns as the reliability CSV |
| `results/full_vlm_ablation.csv` | Per-seed rows: `arm,seed,nte,ssf,phase_acc,sim_safety,adaptation_time_min` |
| `results/full_vlm_ablation_summary.csv` | Per-arm mean and sample SD plus the formatted Table 6 row |
| `results/full_vlm_ablation_report.json` | Full protocol record, per-seed rows, summaries, and Table 6 rows |

In the per-seed ablation CSV, `nte`, `ssf`, and `phase_acc` are stored in the raw units returned by `evaluate` (`surgeonadaptrl.vlm_experiments`); the Table 6 row converts NTE to x1e-2, SSF to percent, and reports adaptation time in minutes, matching the manuscript caption.

## Resources

- **Dataset manifests**: CATARACTS official 25/25 split manifest and the Cataract-1K 56-video subset manifest; obtain datasets through `dataset_urls.txt` and keep split files under `data/`.
- **Frozen VLM checkpoints**: visual and text TorchScript exports at the paths configured in `configs/vlm_full.yaml`; distributed separately from the repository and licensed under their originating models' terms.
- **Per-seed outcomes**: the per-seed CSVs produced by the commands above (`results/per_seed_results.csv`, timing log, per-arm ablation CSV) are the inputs for the inferential scripts.
- **AMBF scene assets**: the physics-based simulator environment and surgical scene assets are required for `sim_safety` and safety-refinement runs. They are not redistributed in this repository; the AMBF Surgical Simulation Framework and the study-specific scene assets must be obtained under their respective access terms.

After the runs complete, replace the manuscript/response placeholders listed in `code_repository_changes.md` with the values printed by these scripts (phase agreement/kappa, Table 1 `Adapt. Time`, Section 4.6 adjusted p-values and 95% CIs, and Table 6 lower-block rows).
