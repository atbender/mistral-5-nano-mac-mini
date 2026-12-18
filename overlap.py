"""Overlap shared expert and attention calculations with reading routed experts."""

import mlx.core as mx
from nemochonk_mlx.model import MistralLatentMoE


def parallel_moe(self, ffn_input, shortcut_input):
    inds, weights = self._route(shortcut_input)
    mx.async_eval(inds, weights)
    z = self.routed_expert_down_proj(shortcut_input)
    shared = self.shared_experts(ffn_input)
    mx.async_eval(z, shared)
    expert_outs = self.experts(z, inds)
    routed = mx.sum(expert_outs * weights[..., None], axis=-2)
    routed = self.routed_expert_up_proj(self.routed_expert_norm(routed))
    return routed + shared


def enable():
    MistralLatentMoE.__call__ = parallel_moe
