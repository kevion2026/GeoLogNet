"""A small causal Transformer, sized to match a GeoLogNet arm.

This exists only as a baseline for the architecture comparison: the question is whether the
sparse-graph design earns its place against the simplest thing that works. It is therefore
deliberately conventional — pre-norm blocks, multi-head self-attention, an MLP with the usual
expansion, tied output head — and makes no attempt to be clever.

It shares the contract of :class:`geolognet.GeoLogNetForCausalLM` where the comparison needs
it: ``forward(input_ids, labels=...)`` returns an object with ``.logits`` and ``.loss``,
``num_parameters()`` counts weights, and ``save_pretrained``/``from_pretrained`` exist so both
arms can be measured with the same sizing and memory tools.

Sizing is by parameter count, not by layer count: ``match_parameters`` solves for a width and
depth that land near a target so the comparison is not accidentally a comparison of sizes.
"""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class TransformerConfig:
    """Baseline configuration; only the fields the comparison sets are exposed."""

    vocab_size: int = 256
    hidden_size: int = 64
    layers: int = 4
    heads: int = 4
    ffn_multiplier: int = 4
    max_position_embeddings: int = 512
    dropout: float = 0.0
    eos_token_id: int = 1
    pad_token_id: int = 0
    model_type: str = "transformer_baseline"

    def validate(self):
        if self.hidden_size % self.heads:
            raise ValueError("hidden_size must be divisible by heads")
        if self.vocab_size < 2 or self.hidden_size < 1 or self.layers < 1:
            raise ValueError("vocab_size, hidden_size and layers must be positive")

    def clone(self, **changes):
        values = dataclasses.asdict(self)
        values.update(changes)
        return TransformerConfig(**values)

    def to_dict(self):
        return dataclasses.asdict(self)

    def save_pretrained(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.json").write_text(
            json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_pretrained(cls, directory):
        values = json.loads((Path(directory) / "config.json").read_text(encoding="utf-8"))
        known = {field.name for field in dataclasses.fields(cls)}
        return cls(**{key: value for key, value in values.items() if key in known})


class CausalSelfAttention(nn.Module):
    """Standard multi-head causal attention over the whole prefix."""

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.heads = config.heads
        self.head_dim = config.hidden_size // config.heads
        self.query = nn.Linear(config.hidden_size, config.hidden_size)
        self.key = nn.Linear(config.hidden_size, config.hidden_size)
        self.value = nn.Linear(config.hidden_size, config.hidden_size)
        self.out = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = config.dropout

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        batch, length, width = hidden.shape
        shape = (batch, length, self.heads, self.head_dim)
        query = self.query(hidden).view(shape).transpose(1, 2)
        key = self.key(hidden).view(shape).transpose(1, 2)
        value = self.value(hidden).view(shape).transpose(1, 2)
        attended = F.scaled_dot_product_attention(
            query, key, value, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0)
        return self.out(attended.transpose(1, 2).reshape(batch, length, width))


class Block(nn.Module):
    """Pre-norm attention followed by pre-norm MLP, both residual."""

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size)
        self.attention = CausalSelfAttention(config)
        self.norm2 = nn.LayerNorm(config.hidden_size)
        inner = config.hidden_size * config.ffn_multiplier
        self.mlp = nn.Sequential(nn.Linear(config.hidden_size, inner), nn.GELU(),
                                 nn.Linear(inner, config.hidden_size))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = hidden + self.attention(self.norm1(hidden))
        return hidden + self.mlp(self.norm2(hidden))


class TransformerForCausalLM(nn.Module):
    """Minimal decoder-only Transformer used only as a comparison baseline."""

    def __init__(self, config: TransformerConfig):
        super().__init__()
        config.validate()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.hidden_size,
                                      padding_idx=config.pad_token_id)
        self.position_embedding = nn.Embedding(config.max_position_embeddings,
                                               config.hidden_size)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.layers)])
        self.norm = nn.LayerNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight
        self.apply(self._init)

    @staticmethod
    def _init(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)

    def num_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None,
                *, attention_mask: Optional[torch.Tensor] = None, **_compat):
        """Causal LM forward.

        ``attention_mask`` is accepted and honoured because the comparison trains on padded
        batches; ``**_compat`` absorbs the GeoLogNet-only keywords (``idea_index``,
        ``prompt_length`` and friends) so one harness can drive either model without
        special-casing.
        """
        squeezed = input_ids.dim() == 1
        if squeezed:
            input_ids = input_ids.unsqueeze(0)
        length = input_ids.shape[1]
        if length > self.config.max_position_embeddings:
            raise ValueError("input exceeds max_position_embeddings")
        positions = torch.arange(length, device=input_ids.device)
        hidden = self.embedding(input_ids) + self.position_embedding(positions)[None]
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(0) if attention_mask.dim() == 1 else attention_mask
            # Zero out padded positions so they cannot influence the residual stream.
            hidden = hidden * mask.unsqueeze(-1).to(hidden.dtype)
        for block in self.blocks:
            hidden = block(hidden)
        logits = self.lm_head(self.norm(hidden))
        loss = None
        if labels is not None:
            target = labels.unsqueeze(0) if labels.dim() == 1 else labels
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                                   target[:, 1:].reshape(-1), ignore_index=-100)
        if squeezed:
            logits = logits.squeeze(0)
        return type("TransformerOutput", (), {"logits": logits, "loss": loss})()

    # ---- persistence -----------------------------------------------------
    def save_pretrained(self, directory):
        directory = Path(directory)
        self.config.save_pretrained(directory)
        state = {key: value for key, value in self.state_dict().items()
                 if key != "lm_head.weight"}
        torch.save(state, directory / "pytorch_model.bin")
        return directory

    @classmethod
    def from_pretrained(cls, directory):
        directory = Path(directory)
        model = cls(TransformerConfig.from_pretrained(directory))
        state = torch.load(directory / "pytorch_model.bin", map_location="cpu")
        model.load_state_dict(state, strict=False)
        model.lm_head.weight = model.embedding.weight
        return model.eval()


def attention_parameters(hidden: int, layers: int, ffn_multiplier: int) -> int:
    """Parameter count excluding embeddings, for the sizing solve."""
    per_layer = 4 * hidden * hidden + 2 * hidden + 2 * hidden
    inner = hidden * ffn_multiplier
    per_layer += 2 * hidden * inner + hidden + inner
    return layers * per_layer


def match_parameters(target: int, vocab_size: int, *, ffn_multiplier: int = 4,
                     max_position_embeddings: int = 512, heads_fallback: int = 4,
                     widths=None, depths=(2, 3, 4, 6, 8, 12)) -> TransformerConfig:
    """Pick a width and depth whose parameter count lands closest to ``target``.

    Sizing by parameters rather than by depth is what makes the comparison meaningful: two
    arms with the same budget but different widths would differ in more than architecture.
    Tied embeddings are counted once, which is how the real model stores them.
    """
    widths = widths or (32, 48, 64, 96, 128, 160, 192, 256, 320, 384, 512)
    best = None
    for width in widths:
        for layers in depths:
            heads = heads_fallback
            while heads > 1 and width % heads:
                heads -= 1
            embeddings = vocab_size * width + max_position_embeddings * width
            total = embeddings + attention_parameters(width, layers, ffn_multiplier)
            gap = abs(total - target)
            if best is None or gap < best[0]:
                best = (gap, TransformerConfig(
                    vocab_size=vocab_size, hidden_size=width, layers=layers, heads=heads,
                    ffn_multiplier=ffn_multiplier,
                    max_position_embeddings=max_position_embeddings))
    return best[1]
