"""GeoLogNet: a sparse graph causal language model.

Used the way any causal LM from ``transformers`` is used::

    from geolognet import SparseGraphConfig, GeoLogNetForCausalLM, GenerationConfig, generate

    config = SparseGraphConfig(hidden_size=256, cluster_count=64, idea_codes=8)
    model = GeoLogNetForCausalLM(config)
    output = generate(model, ids, GenerationConfig(max_new_tokens=200, temperature=0.0))

The architecture differs from a Transformer in four ways, all of them visible through
this API:

* Sparse graph propagation replaces full self-attention. Each position reads a bounded
  number of earlier positions, so per-token cost does not grow with sequence length.
* Prompt reasoning runs once per request. The token loop carries a recurrent workspace
  and can read a bounded set of original prompt/body tokens.
* Long context is held in a hierarchical memory (recent window, committed leaf blocks,
  merged parents) and read by one or two hops of retrieval.
* Stopping is its own head, decided before the body distribution is normalised, and the
  article's discrete idea code is drawn once from a random stream separate from the body.
"""

from .configuration_geolognet import SparseGraphConfig
from .capability import ReasoningWorkspace
from .generation_geolognet import (GenerationAttempt, GenerationConfig, GenerationOutput,
                                   GeoLogNetGenerator, generate)
from .memory import (HierarchicalMemory, MemoryNode, Relation, RetrievalOutput,
                     TwoHopRetriever)
from .modeling_geolognet import CausalLMOutput, GeoLogNetForCausalLM, NeuronClusters
from .neural_memory import MemoryRead, NeuralBank, NeuralMemory
from .discrete_propagation import DiscreteCache, DiscreteTrace, HardState
from .transformer_router import TransformerRouter

__all__ = [
    "SparseGraphConfig",
    "GeoLogNetForCausalLM",
    "CausalLMOutput",
    "NeuronClusters",
    "NeuralMemory",
    "NeuralBank",
    "MemoryRead",
    "DiscreteCache",
    "DiscreteTrace",
    "HardState",
    "TransformerRouter",
    "ReasoningWorkspace",
    "GenerationConfig",
    "GenerationOutput",
    "GenerationAttempt",
    "GeoLogNetGenerator",
    "generate",
    "HierarchicalMemory",
    "MemoryNode",
    "Relation",
    "RetrievalOutput",
    "TwoHopRetriever",
]

__version__ = "0.1.0"
