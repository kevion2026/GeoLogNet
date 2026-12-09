"""Bounded Transformer control plane for GLN's hard sparse execution plane.

Only the current workspace, already opened descriptors and a bounded action log
enter attention. The result is a categorical ACTION, never a mixture of historical
contents. No token-history attention or full-history candidate scoring occurs.
"""
import torch
from torch import nn


class TransformerRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        d, w = config.hidden_size, config.router_width
        self.action_sizes = {
            'entry': 7, 'root': config.max_position_embeddings.bit_length()+16,
            'branch': 3, 'offset': max(config.local_window, config.trace_bucket_slots, config.workspace_slots),
            'successor': 2, 'semantic': config.trace_buckets, 'binding_slot': config.workspace_slots,
            'binding_action': 5, 'scope_action': 3, 'plan_action': 3,
            'plan_slot': config.plan_slots, 'plan_read': config.plan_slots,
            'binding_read': config.workspace_slots, 'expert': max(1, config.cluster_count),
            'copy': config.discrete_edge_budget, 'index': config.trace_buckets,
        }
        self.kinds = {name: i for i, name in enumerate(self.action_sizes)}
        self.state_projection = nn.Linear(d, w)
        self.descriptor_projection = nn.Linear(d, w)
        self.metadata = nn.Linear(4, w)
        self.kind_embedding = nn.Embedding(len(self.kinds), w)
        self.channel_embedding = nn.Embedding(config.discrete_channels, w)
        self.action_embedding = nn.Embedding(max(self.action_sizes.values()), w)
        self.descriptor_position = nn.Embedding(config.router_descriptor_tokens, w)
        self.position = nn.Embedding(self.max_context_tokens, w)
        layer = nn.TransformerEncoderLayer(w, config.router_heads, 2*w,
            dropout=0., activation='gelu', batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, config.router_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(w)
        self.heads = nn.ModuleDict({name: nn.Linear(w, size) for name, size in self.action_sizes.items()})

    @property
    def max_context_tokens(self):
        return 1+self.config.router_history+self.config.router_descriptor_tokens

    def forward(self, z, kind, *, channel=0, history=(), descriptors=(), metadata=None):
        if len(history) > self.config.router_history:
            raise ValueError('router action history exceeds its fixed budget')
        if len(descriptors) > self.config.router_descriptor_tokens:
            raise ValueError('router descriptors exceed their fixed budget')
        query = self.state_projection(z) + self.kind_embedding.weight[self.kinds[kind]]
        query = query + self.channel_embedding.weight[channel]
        if metadata is not None:
            query = query + self.metadata(metadata.to(z))
        tokens = list(history)
        for i, descriptor in enumerate(descriptors):
            tokens.append(self.descriptor_projection(descriptor) + self.descriptor_position.weight[i])
        tokens.append(query)
        hidden = torch.stack(tokens)[None]
        hidden = hidden + self.position.weight[:hidden.shape[1]][None]
        # One bounded causal snapshot, with the decision query LAST. No future
        # actions or unseen descriptors are present, so no within-snapshot mask.
        output = self.transformer(hidden)
        logits = self.heads[kind](self.norm(output[0, -1]))
        return logits, hidden.shape[1]

    def feedback(self, history, kind, chosen, channel=0):
        if not self.config.router_history:
            return ()
        token = (self.kind_embedding.weight[self.kinds[kind]] + self.action_embedding.weight[chosen]
                 + self.channel_embedding.weight[channel])
        return tuple((list(history)+[token])[-self.config.router_history:])
