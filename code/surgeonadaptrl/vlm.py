"""Paired checkpoint encoders and semantic conditioning for the trajectory policy."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn

from .configuration import VLMConfig

# Study-specific ten-class phase taxonomy (manuscript Section 3.3).
PHASE_TERMS: tuple[str, ...] = (
    "idle",
    "toric marking",
    "incision",
    "viscous agent injection",
    "capsulorhexis",
    "hydrodissection",
    "phacoemulsification",
    "irrigation/aspiration",
    "capsular polishing",
    "lens implantation",
)

# Representative instrument vocabulary for the instrument prompt bank.
INSTRUMENT_TERMS: tuple[str, ...] = (
    "irrigating cystotome",
    "capsulorhexis forceps",
    "phacoemulsification probe",
    "irrigation/aspiration handpiece",
    "primary incision knife",
    "secondary incision knife",
    "lens injector",
    "forceps",
    "sinus microkeratome",
    "micromanipulator",
    "lens fragment forceps",
    "secondary knife",
    "primary knife",
    "irrigation handpiece",
    "aspiration handpiece",
    "cannula",
    "marker",
    "speculum",
    "cataract handpiece",
)

# Operative-intent vocabulary for the action prompt bank.
ACTION_TERMS: tuple[str, ...] = (
    "grasping tissue",
    "injecting viscous agent",
    "aspirating material",
    "creating an incision",
    "implanting the lens",
    "marking the cornea",
    "emulsifying the lens",
    "irrigating the anterior chamber",
    "polishing the capsule",
    "stabilizing the eye",
)

_BANKS: dict[str, tuple[str, ...]] = {
    "phase": PHASE_TERMS,
    "instrument": INSTRUMENT_TERMS,
    "action": ACTION_TERMS,
}


def prompt_text(bank: str, term: str) -> str:
    """Render the text input for a semantic category."""
    if bank == "phase":
        return f"The surgical phase is {term}"
    if bank == "instrument":
        return f"The visible instrument is {term}"
    if bank == "action":
        return f"The instrument is performing {term}"
    raise ValueError(f"unknown prompt bank: {bank}")


def _load_encoder(checkpoint: str) -> nn.Module:
    if not checkpoint:
        raise ValueError("an encoder checkpoint is required for VLM conditioning")
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError("VLM encoder checkpoint does not exist")
    encoder = torch.jit.load(str(path), map_location="cpu")
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    return encoder


def _normalise_embeddings(values: Tensor, count: int, dim: int) -> Tensor:
    if not isinstance(values, Tensor) or tuple(values.shape) != (count, dim):
        raise ValueError(f"encoder output must have shape ({count}, {dim})")
    values = values.float()
    norms = values.norm(dim=-1, keepdim=True)
    if not bool(torch.isfinite(values).all()) or bool((norms <= 1e-8).any()):
        raise ValueError("encoder returned nonfinite or zero-length embeddings")
    return values / norms


class FrozenTextEncoder(nn.Module):
    """Frozen ``E_l``: prompts map to unit-norm embeddings in a shared space."""

    def __init__(self, checkpoint: str, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.encoder = _load_encoder(checkpoint)

    def train(self, mode: bool = True) -> FrozenTextEncoder:
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, bank: str, terms: tuple[str, ...]) -> Tensor:
        prompts = [prompt_text(bank, term) for term in terms]
        return _normalise_embeddings(self.encoder(prompts), len(prompts), self.dim)


class FrozenVisualEncoder(nn.Module):
    """Frozen image encoder with checkpoint-defined image preprocessing."""

    def __init__(self, checkpoint: str, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.encoder = _load_encoder(checkpoint)

    def train(self, mode: bool = True) -> FrozenVisualEncoder:
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, frames: Tensor) -> Tensor:
        return _normalise_embeddings(self.encoder(frames), frames.size(0), self.dim)


class VLMConditioning(nn.Module):
    """Compute visual and weighted text context from paired frozen encoders."""

    def __init__(self, config: VLMConfig) -> None:
        super().__init__()
        if config.backend != "torchscript":
            raise ValueError("VLM conditioning requires the torchscript checkpoint backend")
        if config.embedding_dim <= 0 or config.temperature <= 0:
            raise ValueError("embedding dimension and temperature must be positive")
        if not config.banks or len(set(config.banks)) != len(config.banks):
            raise ValueError("prompt banks must be nonempty and distinct")
        self.config = config
        self.visual = FrozenVisualEncoder(config.visual_checkpoint, config.embedding_dim)
        self.text = FrozenTextEncoder(config.text_checkpoint, config.embedding_dim)
        bank_embeddings: dict[str, Tensor] = {}
        for bank in config.banks:
            if bank not in _BANKS:
                raise ValueError(f"unknown prompt bank: {bank}")
            bank_embeddings[bank] = self.text.forward(bank, _BANKS[bank])
        self.bank_embeddings = nn.ParameterDict(
            {bank: nn.Parameter(values, requires_grad=False) for bank, values in bank_embeddings.items()}
        )
        self.context_dim = (
            config.embedding_dim if config.visual_only else config.embedding_dim * (1 + len(config.banks))
        )

    def forward(self, frames: Tensor) -> Tensor:
        batch, steps, channels, height, width = frames.shape
        flat = frames.reshape(batch * steps, channels, height, width)
        visual = self.visual(flat).reshape(batch, steps, -1)
        if self.config.visual_only:
            return visual
        parts = [visual]
        generator = torch.Generator().manual_seed(self.config.seed)
        for bank, embeddings in self.bank_embeddings.items():
            logits = visual @ embeddings.T / self.config.temperature
            weights = torch.softmax(logits, dim=-1)
            representation = weights @ embeddings.unsqueeze(0)
            if self.config.shuffle_prompts:
                permutation = torch.randperm(steps, generator=generator)
                representation = representation[:, permutation, :]
            parts.append(representation)
        return torch.cat(parts, dim=-1)


class VLMFusion(nn.Module):
    """Shared context projection scaled by a trainable scalar gate."""

    def __init__(self, config: VLMConfig, hidden: int) -> None:
        super().__init__()
        self.conditioning = VLMConditioning(config)
        self.projection = nn.Linear(self.conditioning.context_dim, hidden)
        self.gate = nn.Parameter(torch.tensor(float(config.gate_init)))

    def forward(self, frames: Tensor) -> Tensor:
        context = self.conditioning(frames)
        return self.gate * self.projection(context)
