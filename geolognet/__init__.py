"""GeoLogNet: recurrent sparse propagation and causal language modeling.

``RecurrentPropagationFramework`` is the reusable execution foundation: shared
GLN computation, address-only routing, learned control, persistent workspaces,
backtracking and bounded runs. ``IterativeProofReasoner`` supplies the structured
logic adapter, with full-run and stepped/session APIs using that same executor.
The causal-LM classes below retain their existing checkpoints and call contracts.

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
from .proof_cooperation import (ProofConfig, ProofFact, ProofResult, SparseProofReasoner,
                                GLNProofKernel, AddressOnlyTransformer)
from .iterative_propagation import IterativeProofConfig, IterativeProofReasoner
from .mixed_logic import (AND_RULE, ATOM, CONSEQUENT_ROLE, OR_RULE, Knowledge, LogicNode,
    MixedAddressTransformer, MixedGLNKernel, MixedLogicConfig, MixedProofAdapter,
    MixedProofReasoner, MixedProofResult, MixedProofTrace, router_role_labels)
from .propagation_framework import (ControlDecision, PropagationAction, PropagationAdapter,
    PropagationBudget, PropagationProposal, PropagationSession, PropagationTrace,
    PropagationWorkspace, RecurrentPropagationFramework)
from .mixed_memory import (DeepMixedProver, DeepProof, Lemma, LemmaLedger, MixedMemoryConfig,
    SegmentReport, chain_problem, verify_certificate)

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
    "ProofConfig",
    "ProofFact",
    "ProofResult",
    "SparseProofReasoner",
    "GLNProofKernel",
    "AddressOnlyTransformer",
    "IterativeProofConfig",
    "IterativeProofReasoner",
    "MixedLogicConfig",
    "LogicNode",
    "Knowledge",
    "MixedGLNKernel",
    "MixedAddressTransformer",
    "MixedProofAdapter",
    "MixedProofReasoner",
    "MixedProofResult",
    "MixedProofTrace",
    "router_role_labels",
    "MixedMemoryConfig",
    "Lemma",
    "SegmentReport",
    "DeepProof",
    "LemmaLedger",
    "DeepMixedProver",
    "verify_certificate",
    "chain_problem",
    "ATOM",
    "AND_RULE",
    "OR_RULE",
    "CONSEQUENT_ROLE",
    "RecurrentPropagationFramework",
    "PropagationAction",
    "PropagationAdapter",
    "PropagationBudget",
    "PropagationWorkspace",
    "PropagationSession",
    "PropagationTrace",
    "PropagationProposal",
    "ControlDecision",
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

__version__ = "0.3.1"
