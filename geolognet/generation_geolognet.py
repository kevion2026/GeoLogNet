"""Text generation with the two-stage contract.

``generate`` keeps the same shape as a Transformers call — ids in, ids out — but the
stop decision is made before the body distribution is normalised, and the article's
discrete idea code is drawn once, before the first body token, from its own random
stream. Two streams mean fixing the body seed and the idea seed independently
reproduces the same article, and either can be varied on its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import torch
from torch.nn import functional as F

from .configuration_geolognet import SparseGraphConfig
from .memory import HierarchicalMemory, RetrievalOutput
from .modeling_geolognet import GeoLogNetForCausalLM


@dataclass
class GenerationConfig:
    """Decoding parameters, mirroring the fields a Transformers user expects."""

    max_new_tokens: int = 256
    temperature: float = 0.0
    top_k: int = 16
    top_p: float = 0.95
    repetition_penalty: float = 1.1
    stop_threshold: float = 0.5
    do_sample: bool = False
    # Idea-variable controls. ``plan_id`` forces a branch, ``banned_ideas`` records the
    # branches already shown so a regenerate request reaches a different article.
    plan_id: Optional[int] = None
    banned_ideas: Sequence[int] = ()
    use_idea: bool = True
    seed: Optional[int] = None
    idea_seed: Optional[int] = None

    def __post_init__(self):
        for name in ("max_new_tokens", "top_k"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if not 0 <= self.temperature < float("inf"):
            raise ValueError("temperature must be finite and nonnegative")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if not 0 < self.repetition_penalty < float("inf"):
            raise ValueError("repetition_penalty must be finite and positive")
        if not 0 <= self.stop_threshold < float("inf"):
            raise ValueError("stop_threshold must be finite and nonnegative")

    def to_dict(self) -> Dict[str, object]:
        return {key: getattr(self, key) for key in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, values: Dict[str, object]):
        known = set(cls.__dataclass_fields__)
        return cls(**{key: value for key, value in values.items() if key in known})


@dataclass
class GenerationOutput:
    """Generated ids plus what the run actually did.

    ``finished`` distinguishes a natural end from a budget cutoff; a caller that
    silently loses that distinction cannot tell a complete article from a truncated one.
    """

    sequences: torch.Tensor
    new_tokens: int = 0
    finished: str = "budget"
    idea_index: Optional[int] = None
    idea_probability: Optional[float] = None
    retrieval: List[GenerationAttempt] = field(default_factory=list)

    @property
    def natural_end(self) -> bool:
        return self.finished == "eos"

    def texts(self, tokenizer) -> List[str]:
        return [tokenizer.decode(row.tolist(), skip_special_tokens=True)
                for row in self.sequences]


@dataclass
class GenerationAttempt:
    """Per-step record of what the run did.

    Only fields this loop can actually observe are present. An earlier version also
    declared ``spans`` and ``triggered``, which the loop never filled: a caller reading
    them would see empty lists and conclude retrieval had found nothing, rather than that
    the field was never wired. Span-level tracing lives in
    :meth:`TwoHopRetriever.retrieve`, which callers can invoke directly.
    """

    position: int
    idea_index: Optional[int] = None
    stop_probability: float = 0.0
    candidate: int = -1
    memory_nodes_scored: int = 0
    memory_nodes_read: int = 0
    memory_tokens_scored: int = 0
    memory_tokens_active: int = 0
    route_steps: int = 0
    descriptors_read: int = 0
    edges_executed: int = 0
    scan_coverage: List[int] = field(default_factory=list)
    router_calls: int = 0
    router_tokens: int = 0
    router_max_context: int = 0
    router_attention_pairs: int = 0


class _Streamer:
    """Wraps the output stream so partial text reaches the caller as it is produced.

    Without a tokenizer there is no text to emit, so the callback receives the token id
    as a string instead of nothing at all: a silently empty stream looks identical to a
    broken generator, and the caller cannot tell which happened.
    """

    def __init__(self, callback: Optional[Callable[[str], None]], tokenizer):
        self.callback, self.tokenizer = callback, tokenizer
        self.tokens = []
        self.emitted = ""

    def push(self, token: int):
        if self.callback is None:
            return
        if self.tokenizer is None:
            self.callback(str(token))
            return
        self.tokens.append(token)
        # A UTF-8 character may span several tokens. Comparing each partial decode to
        # the previous decode loses the character when a replacement glyph becomes real.
        text = self.tokenizer.decode(self.tokens, skip_special_tokens=True).rstrip("\ufffd")
        self._emit(text)

    def _emit(self, text):
        if text.startswith(self.emitted) and len(text) > len(self.emitted):
            self.callback(text[len(self.emitted):])
            self.emitted = text

    def finish(self):
        if self.callback is not None and self.tokenizer is not None:
            self._emit(self.tokenizer.decode(self.tokens, skip_special_tokens=True))


class GeoLogNetGenerator:
    """Mixin-style helper bound to a model; kept separate so the model stays pure."""

    def __init__(self, model: GeoLogNetForCausalLM, tokenizer=None):
        self.model = model
        self.tokenizer = tokenizer

    def generate(self, input_ids: torch.Tensor, config: Optional[GenerationConfig] = None,
                 *, session: Optional[HierarchicalMemory] = None,
                 on_text: Optional[Callable[[str], None]] = None) -> GenerationOutput:
        """Run one article.

        ``session`` carries the memory across calls; when given it is advanced in place
        so a caller can continue the same conversation, which is the only stateful part
        of the design.
        """
        config = config or GenerationConfig()
        model = self.model
        was_training = model.training
        model.eval()
        try:
            return self._generate(input_ids, config, session, on_text)
        finally:
            if was_training:
                model.train()

    @torch.inference_mode()
    def _generate(self, input_ids, config: GenerationConfig, session, on_text) -> GenerationOutput:
        model = self.model
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        if input_ids.dim() != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
            raise ValueError("generate expects one nonempty sequence")
        device = input_ids.device
        limit = model.config.max_position_embeddings
        if input_ids.shape[1] > limit:
            raise ValueError(
                f"prompt of {input_ids.shape[1]} tokens exceeds the context limit of {limit}")

        # Two independent streams: the body sampler and the idea sampler must not
        # perturb each other, or fixing one seed would not reproduce an article.
        body_generator = None
        idea_generator = None
        if config.seed is not None:
            body_generator = torch.Generator(device=device).manual_seed(int(config.seed))
        if config.idea_seed is not None:
            idea_generator = torch.Generator(device=device).manual_seed(int(config.idea_seed))

        output = GenerationOutput(sequences=input_ids, finished="budget")
        if config.max_new_tokens <= 0:
            # A zero budget is a legitimate request and must produce zero new tokens
            # rather than one token from the prefill step.
            return output

        # Session history is read as a bounded snapshot once, and only appended after the
        # request succeeds, so a failed run cannot corrupt the conversation state.
        memory = session if session is not None else HierarchicalMemory(model.config)
        if self.tokenizer is not None and getattr(memory, "_decoder", None) is None:
            memory.set_decoder(lambda token: self.tokenizer.decode([token], skip_special_tokens=False))
        session_length = memory.next_position if session is not None else 0
        streamer = _Streamer(on_text, self.tokenizer)

        # One forward over the prompt: the branch is drawn from the last prompt position,
        # then that same pass is frozen into a cache. Nothing after this re-encodes it.
        # The cache carries per-request absolute positions; session history is reached
        # through ``position_offset`` so its monotonic positions never index the finite
        # position-embedding table.
        reasoned = model.encode_prompt(input_ids)
        idea_index: Optional[int] = None
        idea_probability: Optional[float] = None
        if config.use_idea or config.plan_id is not None:
            idea_index, idea_probability = model.sample_idea(
                model.idea_head(reasoned), idea_generator, plan_id=config.plan_id,
                banned=config.banned_ideas)
        output.idea_index, output.idea_probability = idea_index, idea_probability
        # Select the branch before the output prefill: changing only cache.idea_index
        # left the first token and all stored prompt signals on the expected idea instead.
        prompt = model.prefill(input_ids, reasoned_prefix=reasoned, idea_index=idea_index,
                               memory=memory if session is not None else None,
                               position_offset=session_length, prompt_length=input_ids.shape[1])
        cache = prompt.cache
        # Keep the chosen branch in the cache so every later step reuses the same plan.
        cache.idea_index = idea_index

        sequence = input_ids[0].tolist()
        produced: List[int] = []
        logits = prompt.logits[0, -1]
        stop_probability = float(prompt.stop_probability[0, -1]) if prompt.stop_probability is not None else 0.0
        memory_read = prompt.memory_read
        discrete_trace = prompt.discrete_trace

        for step in range(config.max_new_tokens):
            attempt = GenerationAttempt(position=len(sequence), idea_index=idea_index,
                                        stop_probability=round(stop_probability, 4))
            if memory_read is not None:
                attempt.memory_nodes_scored = int(memory_read.visited[0, -1])
                attempt.memory_nodes_read = int(memory_read.read_nodes[0, -1])
                attempt.memory_tokens_scored = memory_read.token_candidates
                attempt.memory_tokens_active = int((memory_read.copy_weights[0, -1] > 0).sum())
            if discrete_trace is not None:
                record = discrete_trace.steps[0][-1]
                if record is not None:
                    attempt.route_steps = record.route_steps
                    attempt.descriptors_read = record.descriptors_read
                    attempt.edges_executed = record.edges_executed
                    attempt.memory_tokens_active = record.token_nodes_read
                    attempt.scan_coverage = list(record.scan_coverage)
                    attempt.router_calls = record.router_calls
                    attempt.router_tokens = record.router_tokens
                    attempt.router_max_context = record.router_max_context
                    attempt.router_attention_pairs = record.router_attention_pairs
            output.retrieval.append(attempt)

            # Two-stage decision: stop first, then sample the body. A joint softmax would
            # let the end token win almost every step.
            if stop_probability >= config.stop_threshold:
                output.finished = "eos"
                break
            if len(sequence) >= limit:
                # No room left for another token. Checking here rather than only after an
                # append is what keeps the output inside the context: with the prompt at
                # exactly the limit the old order emitted one token past it (measured
                # 25 tokens against a limit of 24).
                output.finished = "budget"
                break
            scores = self._body_logits(logits, sequence, config)
            token = self._choose(scores, config, body_generator)
            attempt.candidate = int(token)
            sequence.append(token)
            produced.append(token)
            streamer.push(token)
            output.new_tokens += 1
            if token == model.config.eos_token_id:
                output.finished = "eos"
                break
            if len(sequence) >= limit:
                # The remaining context is exhausted; report it as a budget stop instead
                # of letting the next encode fail with a shape error.
                output.finished = "budget"
                break
            if step + 1 == config.max_new_tokens:
                break
            # One new token in, one step of carried state. This is the whole point of the
            # cache: the prefix is not re-encoded.
            step_out = model.decode_step(torch.tensor([[token]], device=device), cache)
            logits = step_out.logits[0, -1]
            stop_probability = (float(step_out.stop_probability[0, -1])
                                if step_out.stop_probability is not None else 0.0)
            memory_read = step_out.memory_read
            discrete_trace = step_out.discrete_trace

        streamer.finish()
        output.sequences = torch.as_tensor([sequence], device=device)
        # Append only after the run, in order: the prompt, then what was produced. Session
        # positions are monotonic and separate from the per-request cache positions.
        if session is not None:
            for offset, token in enumerate(input_ids[0].tolist()):
                session.add(token, session_length + offset)
            for offset, token in enumerate(produced):
                session.add(token, session_length + input_ids.shape[1] + offset)
        return output

    def _body_logits(self, logits: torch.Tensor, sequence: List[int],
                     config: GenerationConfig) -> torch.Tensor:
        """Mask only the tokens that can never be body text.

        The end token is deliberately left available. Stopping is normally decided by
        ``stop_probability``, but suppressing the end token here would remove the only
        other way to finish, so a large ``stop_threshold`` would make generation run to
        the budget with no way out.
        """
        scores = logits.float().clone()
        config_ = self.model.config
        for token in (config_.bos_token_id, config_.pad_token_id):
            if 0 <= token < scores.numel() and token != config_.eos_token_id:
                scores[token] = float("-inf")
        if sequence and config.repetition_penalty > 1:
            for token in set(sequence[-96:]):
                if 0 <= token < scores.numel():
                    current = scores[token]
                    scores[token] = (current / config.repetition_penalty if current >= 0
                                     else current * config.repetition_penalty)
        return scores

    def _choose(self, scores: torch.Tensor, config: GenerationConfig,
                generator: Optional[torch.Generator]) -> int:
        if not config.do_sample or config.temperature <= 0:
            return int(scores.argmax().item())
        scaled = scores / max(1e-5, config.temperature)
        if config.top_k and config.top_k < scaled.numel():
            cut = torch.topk(scaled, config.top_k).values[-1]
            scaled = scaled.masked_fill(scaled < cut, float("-inf"))
        if config.top_p < 1.0:
            ordered, order = scaled.sort(descending=True)
            cumulative = ordered.softmax(-1).cumsum(-1)
            drop = cumulative - ordered.softmax(-1) >= config.top_p
            ordered = ordered.masked_fill(drop, float("-inf"))
            scaled = torch.full_like(scaled, float("-inf")).scatter(0, order, ordered)
        probabilities = scaled.softmax(-1)
        return int(torch.multinomial(probabilities, 1, generator=generator).item())


def generate(model: GeoLogNetForCausalLM, input_ids: torch.Tensor,
             config: Optional[GenerationConfig] = None, *, tokenizer=None,
             session: Optional[HierarchicalMemory] = None,
             on_text: Optional[Callable[[str], None]] = None) -> GenerationOutput:
    """Functional entry point, matching how ``transformers`` exposes generation."""
    return GeoLogNetGenerator(model, tokenizer).generate(
        input_ids, config, session=session, on_text=on_text)
