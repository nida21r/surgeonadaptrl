# VLM-Compatible Personalized Surgical Style Modeling for Ophthalmic Surgery with Meta-Imitation and Reinforcement Learning

SurgeonAdaptRL models surgeon-specific instrument motion in cataract surgery video. The implementation combines a ResNet-50 visual backbone, a transformer trajectory policy, surgeon-specific residual adapters, temporal skill primitives, vision-language conditioning, and constrained policy refinement.

## Installation

```bash
conda env create -f environment.yml
conda activate surgeonadaptrl
pip install --no-deps .
```

The environment files specify Python 3.10, PyTorch 2.0.1, torchvision 0.15.2, and CUDA 11.7. A container can be built with:

```bash
docker build -t surgeonadaptrl:cuda117 .
```

## Data

Official dataset pages are listed in `dataset_urls.txt`. Supply a CSV manifest with the following columns:

```text
image,video,surgeon,frame,phase,x,y,instrument
```

Use pseudonymous numeric surgeon identifiers and instrument-tip coordinates normalized to `[0, 1]`. The `instrument` column is optional. Preserve chronological frame order and keep training and evaluation videos separate. Store images under a project-relative data directory.

CATARACTS provides the primary video cohort. CaDIS supports segmentation-guided trajectory extraction and shares source videos with CATARACTS. Cataract-1K provides an additional phase-annotated cohort.

## Training

Run policy training with the dataset manifest and the desired configuration:

```bash
PYTHONPATH=code torchrun --standalone --nproc_per_node=4 -m surgeonadaptrl.cli --config configs/main.yaml --manifest data/manifest.csv --seed 13
```

`configs/main.yaml` controls input geometry, temporal sampling, model dimensions, optimization, and output locations. Its training schedule uses 200 pretraining epochs, batch size 256, AdamW with learning rate `3e-4` and weight decay `0.01`, 50,000 meta-learning iterations, and 200 target-adaptation updates. Precision, sampling, and batch settings should be selected for the dataset and available hardware.

The policy uses six encoder layers, four decoder layers, hidden width 512, and eight attention heads. Surgeon-specific adapters use a 64-dimensional bottleneck. Skill primitives use a 32-dimensional VAE latent representation and per-phase Gaussian mixtures selected by BIC.

## Vision-language conditioning

VLM conditioning uses paired pretrained encoders loaded from local TorchScript checkpoints. Set `visual_checkpoint`, `text_checkpoint`, and `embedding_dim` in `configs/vlm_full.yaml` before enabling the branch. Checkpoint files and datasets are supplied separately.

The checkpoint interface is:

- The visual export accepts an RGB tensor of shape `(N, 3, H, W)` with values in `[0, 1]` and returns embeddings of shape `(N, embedding_dim)`.
- The text export accepts a list of prompt strings and returns embeddings of shape `(N, embedding_dim)`.
- Both exports must use the same aligned representation space. Each export includes the preprocessing or tokenization required by its pretrained model.

The encoders remain frozen. Phase, instrument, and action prompt representations supply semantic context through a shared projection and a trainable scalar gate. A zero gate removes the semantic contribution.

Configurations for visual-only, shuffled-prompt, and phase-only comparisons inherit from `vlm_full.yaml`. Run comparisons with:

```bash
PYTHONPATH=code python scripts/run_vlm_comparison.py --config configs/vlm_full.yaml --manifest data/manifest.csv --output runs/vlm_comparison
```

## Constrained refinement

The safety interface expects an AMBF-compatible physics-based environment that supplies three-dimensional position, velocity, contact force, and anatomical clearance. These quantities are separate from the normalized image-plane trajectory predictions. The environment and surgical scene assets are supplied separately.

The constraint configuration limits velocity to 15 mm/s and force to 30 mN while maintaining at least 0.2 mm clearance. `SafetyRefiner` implements primal-dual policy updates. The environment integration must provide compatible state and step objects.

## Evaluation

The evaluation modules provide trajectory error, phase accuracy, and Surgeon Style Fidelity. Statistical utilities include paired t-tests, McNemar tests, and Bonferroni correction. Single-run contrasts are descriptive; inferential comparisons require paired outcomes across independent seeds.

The repository contains training and evaluation code. Experimental metrics are calculated from the supplied datasets and model checkpoints.

## Reproducibility

`REPRODUCE.md` documents the environment, data and checkpoint inputs, and the command sequence that regenerates the reported results. It covers the phase-annotation reliability check (`scripts/check_phase_annotations.py`), adaptation-time summary (`scripts/summarize_adaptation_time.py`), paired statistical tests (`scripts/recompute_statistics.py`), and full-VLM motion-component ablations (`scripts/run_full_vlm_ablations.py` with `configs/vlm_ablation_no_adapters.yaml`, `configs/vlm_ablation_no_phase.yaml`, and `configs/vlm_ablation_no_primitives.yaml`).
