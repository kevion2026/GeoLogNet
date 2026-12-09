"""Configuration objects, in the style of ``transformers.PretrainedConfig``.

A config fully determines the architecture: two models built from equal configs have
equal parameter shapes and can exchange state dicts. That property is what makes this
a library rather than a script, so every architectural choice lives here instead of
being hard-coded in a module.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Optional

CONFIG_NAME = "config.json"


@dataclass
class SparseGraphConfig:
    """Architecture of one :class:`~geolognet.modeling.GeoLogNetForCausalLM`.

    The defaults describe the small CPU model used for the writing experiments, not a
    scaled-up model: 256 wide, 2816-wide neuron clusters with two active per token, and
    a 1024-position sparse candidate pool.
    """

    # ---- vocabulary and width -------------------------------------------
    vocab_size: int = 32768
    # Explicit opt-in; old checkpoints and the existing baseline retain their math.
    propagation_architecture: str = "legacy"
    discrete_channels: int = 4
    discrete_blocks: int = 3
    discrete_edge_budget: int = 16
    discrete_route_budget: int = 64
    discrete_policy_weight: float = 1.0
    discrete_value_weight: float = 0.1
    # New discrete models cooperate with a bounded Transformer controller.
    # from_dict restores linear routing for checkpoints predating these fields.
    discrete_router: str = "transformer"
    router_width: int = 32
    router_heads: int = 2
    router_layers: int = 1
    router_history: int = 8
    router_descriptor_tokens: int = 16
    hidden_size: int = 256
    max_position_embeddings: int = 3072
    # Number of earlier positions each token may read. The pool is what keeps cost
    # linear: a token reads this many candidates regardless of how long the text is.
    pool_size: int = 1024
    # Positions always read: the previous 8 steps, plus fixed strides and the prompt
    # start, so local order and the beginning of the text never fall out of reach.
    local_window: int = 8
    stride_positions: int = 4

    # ---- prompt reasoning (stage one) -----------------------------------
    # Stage one runs once per prompt and shares no state with the token loop.
    two_stage: bool = True
    reasoning_rounds: int = 2
    reasoning_fan_out: int = 8
    reasoning_converge: float = 1e-3

    # ---- recurrent output (stage two) -----------------------------------
    # A GRU carries order across the body; the sparse graph supplies the long range.
    output_layers: int = 1
    output_recurrence: bool = True
    dropout: float = 0.0

    # ---- neuron clusters -------------------------------------------------
    # Sparse mixture: every token activates ``cluster_active`` clusters out of
    # ``cluster_count``, which multiplies capacity without multiplying per-token cost.
    cluster_count: int = 64
    cluster_width: int = 2816
    cluster_active: int = 2
    cluster_relay: bool = True
    # ---- expert layout ---------------------------------------------------
    # ``independent``: one up/down matrix per expert (the original layout). It dominates
    #   the weight budget: 64 experts at width 2816 already cost 92,274,688 parameters,
    #   which is 87.8% of the model, while a token only computes 1.37% of it.
    # ``shared``: one dense shared up/down pair, no experts.
    # ``lowrank``: one shared pair plus a per-expert low-rank adapter and a gating
    #   nonlinearity, so every route keeps a distinct transform at a fraction of the
    #   parameters. This is the variant the ablations compare.
    expert_layout: str = "independent"
    expert_rank: int = 16
    expert_balance_weight: float = 0.01
    # New models use nonlinear experts whose update direction and amplitude are
    # learned separately. Configs saved before this field existed retain legacy math.
    expert_update: str = "gated_rms"
    expert_residual_init: float = 0.25
    # ---- bounded token evidence + recurrent deliberation -----------------
    # This is an internal neural core, not an external model, parser or tool.
    capability_core: bool = True
    workspace_slots: int = 8
    scope_depth: int = 8
    deliberation_steps: int = 2
    deliberation_rank: int = 32
    trace_buckets: int = 64
    trace_bucket_slots: int = 4
    exact_read_tokens: int = 16
    slow_state_stride: int = 32
    # ---- sparse propagation chunking --------------------------------------
    # The candidates tensor is [B, L, P, D]; at the default geometry that is 3.00 GiB in
    # FP32; with a fixed pool it grows linearly in length. Chunking over queries
    # keeps the same arithmetic while bounding the live tensor.
    propagation_chunk: int = 64
    # New models preserve ordered evidence and read real parent/child connections.
    # Older checkpoints retain their original mean-block readout when loaded.
    structured_memory: bool = True

    # ---- local activation readout ------------------------------------------
    # "softmax" is the original behaviour: every candidate contributes a weighted share.
    # "local" first picks a few candidates by score and reads only from them and their
    # neighbourhood in original token positions, so a specific value is not diluted by the
    # rest of the pool. The choice is a config field because the difference has to be
    # measured by training both, not argued.
    readout_mode: str = "softmax"
    readout_keep: int = 2
    readout_expand: int = 2
    # ---- memory compression ------------------------------------------------
    # Per-request collection budget: at most ``retrieval_max_spans`` candidates are scored
    # and at most ``retrieval_read_spans`` are read, on the generation path as well as the
    # standalone retriever. Structured memory shares the node budget across both hops;
    # exact-token scoring is bounded by read_spans * leaf_tokens and active token
    # edges by exact_read_tokens. Unchanged session leaves reuse versioned encodings.

    # ---- long-term memory -------------------------------------------------
    # Bounded recurrent memories summarise the prompt and the reply separately. The
    # summary width is ``hidden_size``; there is no separate slot count to configure.
    long_memory: bool = True

    # ---- hierarchical memory and two-hop retrieval -----------------------
    # Recent tokens are kept verbatim; older text is committed into leaf nodes that
    # are merged upward, and retrieval walks that hierarchy in one or two hops.
    recent_tokens: int = 64
    leaf_tokens: int = 32
    leaf_fanout: int = 4
    node_keys: int = 4
    summary_slots: int = 4
    retrieval_branch: int = 4
    retrieval_max_spans: int = 32
    retrieval_read_spans: int = 4
    key_width: int = 32
    two_hop: bool = True

    # ---- paragraph planning and the idea variable ------------------------
    plan_slots: int = 6
    idea_codes: int = 8
    idea_rank: int = 16

    # ---- stopping --------------------------------------------------------
    # The stop decision is its own head, evaluated before the body distribution is
    # normalised, so it never competes with a content token for the same mass.
    stop_head: bool = True

    # ---- special tokens ---------------------------------------------------
    eos_token_id: int = 1
    bos_token_id: int = 0
    pad_token_id: int = 0

    # ---- bookkeeping -------------------------------------------------------
    architectures: list = field(default_factory=lambda: ["GeoLogNetForCausalLM"])
    model_type: str = "geolognet"

    def __post_init__(self):
        self.validate()

    def validate(self):
        """Reject combinations that cannot work, with the reason stated.

        A library fails at construction, not three hundred tokens into a run, so every
        constraint the forward pass relies on is checked here. Each of these was measured
        to break something concrete: ``plan_slots=0`` fails a reshape, ``output_layers=0``
        is rejected by ``nn.GRU``, and ``stride_positions=0`` silently collapses the
        candidate pool so every token reads only its local window.
        """
        if self.propagation_architecture not in {"legacy", "discrete"}:
            raise ValueError("propagation_architecture must be legacy or discrete")
        if self.discrete_router not in {"linear", "transformer"}:
            raise ValueError("discrete_router must be linear or transformer")
        for name in ("router_width", "router_heads", "router_layers", "router_descriptor_tokens"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.router_history) is not int or self.router_history < 0:
            raise ValueError("router_history must be a nonnegative integer")
        if self.router_width % self.router_heads:
            raise ValueError("router_width must divide evenly across router_heads")
        if (self.propagation_architecture == "discrete" and self.discrete_router == "transformer"
                and self.router_descriptor_tokens < 3*self.summary_slots):
            raise ValueError("router_descriptor_tokens must fit current and two child summary slots")
        for name in ("discrete_channels", "discrete_blocks", "discrete_edge_budget",
                     "discrete_route_budget"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("discrete_policy_weight", "discrete_value_weight"):
            if not 0 <= getattr(self, name) < float("inf"):
                raise ValueError(f"{name} must be finite and nonnegative")
        if type(self.structured_memory) is not bool or type(self.output_recurrence) is not bool:
            raise ValueError("structured_memory and output_recurrence must be booleans")
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        if self.hidden_size < 1:
            raise ValueError("hidden_size must be positive")
        for name in ("workspace_slots", "scope_depth", "deliberation_steps", "deliberation_rank",
                     "trace_buckets", "trace_bucket_slots", "exact_read_tokens", "slow_state_stride"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("max_position_embeddings", "cluster_width", "expert_rank",
                     "reasoning_rounds", "reasoning_fan_out", "retrieval_read_spans",
                     "workspace_slots", "scope_depth", "deliberation_steps", "deliberation_rank",
                     "trace_buckets", "trace_bucket_slots", "exact_read_tokens",
                     "slow_state_stride"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if not 0 <= self.dropout <= 1:
            raise ValueError("dropout must be between 0 and 1")
        if not 0 <= self.reasoning_converge < float("inf"):
            raise ValueError("reasoning_converge must be finite and nonnegative")
        if self.pool_size < 2:
            raise ValueError("pool_size must be at least 2")
        if self.local_window < 1:
            raise ValueError("local_window must be positive")
        if self.stride_positions < 1:
            raise ValueError("stride_positions must be positive")
        if self.output_layers < 1:
            raise ValueError("output_layers must be at least 1")
        if self.plan_slots < 1:
            raise ValueError("plan_slots must be at least 1")
        if self.cluster_count < 0:
            raise ValueError("cluster_count cannot be negative")
        if self.cluster_count and not 1 <= self.cluster_active <= self.cluster_count:
            raise ValueError("cluster_active must be between 1 and cluster_count")
        if self.idea_codes < 1:
            raise ValueError("idea_codes must be at least 1")
        if self.idea_rank < 1:
            raise ValueError("idea_rank must be at least 1")
        if self.leaf_tokens < 1 or self.leaf_fanout < 2:
            raise ValueError("leaf_tokens must be positive and leaf_fanout at least 2")
        if self.node_keys < 1:
            raise ValueError("node_keys must be at least 1")
        if self.summary_slots < 1:
            raise ValueError("summary_slots must be at least 1")
        if self.key_width < 1:
            raise ValueError("key_width must be at least 1")
        if self.retrieval_branch < 1:
            raise ValueError("retrieval_branch must be at least 1")
        if self.retrieval_max_spans < 1:
            raise ValueError("retrieval_max_spans must be at least 1")
        if self.retrieval_read_spans > self.retrieval_max_spans:
            raise ValueError("retrieval_read_spans cannot exceed retrieval_max_spans")
        if self.recent_tokens < 1:
            raise ValueError("recent_tokens must be positive")
        # 0 means "one chunk over the whole input"; a negative value is not a size.
        if self.propagation_chunk < 0:
            raise ValueError("propagation_chunk must be 0 or positive")
        if self.expert_layout not in {"independent", "shared", "lowrank"}:
            raise ValueError(
                f"expert_layout must be independent, shared or lowrank, got "
                f"{self.expert_layout!r}")
        if self.expert_update not in {"legacy", "gated_rms"}:
            raise ValueError("expert_update must be legacy or gated_rms")
        if self.readout_mode not in {"softmax", "local"}:
            raise ValueError(f"readout_mode must be softmax or local, got {self.readout_mode!r}")
        if self.readout_mode == "local":
            # These only matter in the local mode; checking them unconditionally would reject a
            # configuration that never uses them.
            if self.readout_keep < 1:
                raise ValueError("readout_keep must be at least 1")
            if self.readout_expand < 0:
                raise ValueError("readout_expand cannot be negative")
        if not 0 < self.expert_residual_init < 1:
            raise ValueError("expert_residual_init must be in (0, 1)")
        if not 0 <= self.expert_balance_weight <= 1:
            raise ValueError("expert_balance_weight must be between 0 and 1; 0 disables it")
        for name in ("eos_token_id", "bos_token_id", "pad_token_id"):
            value = getattr(self, name)
            if not 0 <= value < self.vocab_size:
                raise ValueError(f"{name}={value} is outside the vocabulary of {self.vocab_size}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Dict[str, Any]):
        """Build from a dict, ignoring keys this version does not know.

        Unknown keys are dropped rather than raising so a config written by a newer
        release still loads, which is how ``transformers`` behaves.
        """
        known = {item.name for item in fields(cls)}
        selected = {key: value for key, value in values.items() if key in known}
        # Applying the new normalised nonlinear update to a trained linear checkpoint
        # would silently change its function. Migration must be an explicit new config.
        selected.setdefault("expert_update", "legacy")
        selected.setdefault("capability_core", False)
        selected.setdefault("structured_memory", False)
        selected.setdefault("propagation_chunk", 0)
        selected.setdefault("discrete_router", "linear")
        return cls(**selected)

    def save_pretrained(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / CONFIG_NAME).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return directory / CONFIG_NAME

    @classmethod
    def from_pretrained(cls, directory):
        values = json.loads((Path(directory) / CONFIG_NAME).read_text(encoding="utf-8"))
        return cls.from_dict(values)

    # Small helper so a config can be adjusted fluently, as in ``config.clone(...)``.
    def clone(self, **changes):
        values = self.to_dict()
        values.update(changes)
        return type(self).from_dict(values)

    @property
    def fingerprint(self) -> str:
        """Stable hash of the architectural fields, used to check compatibility."""
        import hashlib

        payload = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()
