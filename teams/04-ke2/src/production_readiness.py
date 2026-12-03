"""Small, config-driven CPU checks for the Team 4 architecture interfaces.

The checks deliberately accept instantiated modules and a normalized config.
This lets the production dimensions and dtype be supplied by the Saturday
briefing without changing test code. KE-gram's memory is expected to be fp32;
the gated residual and depth-attention output follow the activation dtype.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


@dataclass(frozen=True)
class ReadinessConfig:
    """Runtime dimensions and selected architecture settings used by the checks.

    Args:
        batch_size: Number of synthetic packed sequences.
        sequence_length: Number of token positions in each sequence.
        vocab_size: Number of rows in the synthetic byte table.
        model_width: Hidden width expected from KE-gram and depth attention.
        n_layers: Number of model layers; layer indices are zero based.
        max_token_bytes: Width of the synthetic raw-byte rows.
        activation_dtype: ``"float32"`` or ``"bfloat16"`` for hidden states.
        norm_eps: RMS-normalization epsilon from the model config.
        kegram_n: Selected KE-gram order in the production config.
        kegram_layers: Zero-based layers where the caller joins KE-gram output.
        kegram_join: Named integration point, currently ``"pre_spread"``.
        hash_slots: Optional hash table size; zero disables hash terms.
        attention_layer: Zero-based layer for depth-attention checks, separate from KE-gram placement.
    """

    batch_size: int
    sequence_length: int
    vocab_size: int
    model_width: int
    n_layers: int
    max_token_bytes: int = 32
    activation_dtype: str = "float32"
    norm_eps: float = 1e-5
    kegram_n: int = 3
    kegram_layers: tuple[int, ...] = (1,)
    kegram_join: str = "pre_spread"
    hash_slots: int = 0
    attention_layer: int | None = None

    def __post_init__(self) -> None:
        positive = (self.batch_size, self.sequence_length, self.vocab_size,
                    self.model_width, self.n_layers, self.max_token_bytes)
        if any(value <= 0 for value in positive):
            raise ValueError("batch, sequence, vocab, width, layers, and byte capacity must be positive")
        if self.activation_dtype not in _DTYPES:
            raise ValueError(f"unsupported CPU activation dtype: {self.activation_dtype}")
        if self.norm_eps <= 0:
            raise ValueError("norm_eps must be positive")
        if self.kegram_n not in (2, 3):
            raise ValueError("readiness work covers KE-gram orders 2 and 3")
        if self.hash_slots < 0:
            raise ValueError("hash_slots must be nonnegative")
        if self.kegram_join != "pre_spread":
            raise ValueError("the production KE-gram join must be pre_spread")
        if not self.kegram_layers or any(layer < 0 or layer >= self.n_layers for layer in self.kegram_layers):
            raise ValueError("kegram_layers must name valid zero-based model layers")
        if self.attention_layer is not None and not 0 <= self.attention_layer < self.n_layers:
            raise ValueError("attention_layer must name a valid zero-based model layer")

    @property
    def torch_dtype(self) -> torch.dtype:
        """Return the torch dtype associated with ``activation_dtype``."""
        return _DTYPES[self.activation_dtype]


def _check_gradients(module: nn.Module, name: str) -> None:
    grads = []
    for parameter_name, parameter in module.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.grad is None:
            raise AssertionError(f"{name}.{parameter_name} did not receive a gradient")
        if not torch.isfinite(parameter.grad).all():
            raise AssertionError(f"{name}.{parameter_name} has a non-finite gradient")
        grads.append(parameter.grad)
    if not grads or not any(torch.count_nonzero(grad).item() for grad in grads):
        raise AssertionError(f"{name} produced no trainable gradient")


def _check_input_gradient(tensor: torch.Tensor, name: str) -> None:
    if tensor.grad is None or not torch.isfinite(tensor.grad).all():
        raise AssertionError(f"{name} did not receive a finite input gradient")
    if not torch.count_nonzero(tensor.grad).item():
        raise AssertionError(f"{name} input gradient is zero")


def check_kegram(config: ReadinessConfig, gram: nn.Module, tables: nn.Module,
                 ids: torch.Tensor, doc_ids: torch.Tensor, hidden: torch.Tensor) -> dict:
    """Run shape, dtype, document-boundary, and backward checks for a KE-gram module.

    The supplied module must implement the review interface ``memory(ids,
    tables, doc_ids)`` and ``gate(hidden, memory)``. Input tensors are created
    by the caller so this function can be reused with production tables.
    """
    expected_tokens = (config.batch_size, config.sequence_length)
    if tuple(ids.shape) != expected_tokens or tuple(doc_ids.shape) != expected_tokens:
        raise AssertionError(f"ids and doc_ids must have shape {expected_tokens}")
    expected_hidden = (*expected_tokens, config.model_width)
    if tuple(hidden.shape) != expected_hidden or hidden.dtype != config.torch_dtype:
        raise AssertionError(f"hidden must have shape {expected_hidden} and dtype {config.torch_dtype}")
    if getattr(gram, "n", None) != config.kegram_n:
        raise AssertionError("KE-gram order does not match the readiness config")
    memory = gram.memory(ids, tables, doc_ids)
    if tuple(memory.shape) != expected_hidden or memory.dtype != torch.float32:
        raise AssertionError("KE-gram memory must be [batch, sequence, width] float32")
    if not torch.isfinite(memory).all():
        raise AssertionError("KE-gram memory contains non-finite values")
    increment = gram.gate(hidden, memory)
    if tuple(increment.shape) != expected_hidden or increment.dtype != config.torch_dtype:
        raise AssertionError("KE-gram gate must return hidden-shaped values in the activation dtype")
    if not torch.isfinite(increment).all():
        raise AssertionError("KE-gram gate contains non-finite values")
    (memory.square().mean() + increment.float().square().mean()).backward()
    _check_gradients(gram, "kegram")
    _check_input_gradient(hidden, "kegram hidden")
    return {"memory_shape": list(memory.shape), "memory_dtype": str(memory.dtype),
            "gate_dtype": str(increment.dtype), "parameters_with_grad": sum(
                parameter.grad is not None for parameter in gram.parameters() if parameter.requires_grad)}


def check_depth_attention(config: ReadinessConfig, attention: nn.Module,
                          states: list[torch.Tensor], layer: int) -> dict:
    """Run shape, dtype, normalized-weight, causal-depth, and backward checks.

    The supplied module must provide the review-compatible ``weights(layer,
    states)`` and ``mix(layer, states)`` methods. Only state indices up to the
    requested layer may influence its output.
    """
    if layer < 1 or layer >= config.n_layers:
        raise AssertionError("depth-attention layer must be in [1, n_layers)")
    if len(states) <= layer:
        raise AssertionError("states must contain the embedding state and each prior layer state")
    expected = (config.batch_size, config.sequence_length, config.model_width)
    if any(tuple(state.shape) != expected or state.dtype != config.torch_dtype for state in states):
        raise AssertionError(f"all states must have shape {expected} and dtype {config.torch_dtype}")
    weights = attention.weights(layer, states)
    expected_weights = (*expected[:2], layer + 1)
    if tuple(weights.shape) != expected_weights or weights.dtype != config.torch_dtype:
        raise AssertionError("attention weights have the wrong shape or dtype")
    if not torch.isfinite(weights).all() or not torch.allclose(
            weights.float().sum(-1), torch.ones(expected[:2]), atol=2e-3, rtol=2e-3):
        raise AssertionError("attention weights must be finite and sum to one")
    mixed = attention.mix(layer, states)
    if tuple(mixed.shape) != expected or mixed.dtype != config.torch_dtype:
        raise AssertionError("attention mix has the wrong shape or dtype")
    altered_future = list(states)
    altered_future[layer + 1:] = [state + 17 for state in altered_future[layer + 1:]]
    if not torch.equal(mixed, attention.mix(layer, altered_future)):
        raise AssertionError("attention output depends on a future depth state")
    mixed.float().square().mean().backward()
    _check_gradients(attention, "depth_attention")
    for index, state in enumerate(states[:layer + 1]):
        _check_input_gradient(state, f"depth_attention state {index}")
    return {"weights_shape": list(weights.shape), "activation_dtype": str(mixed.dtype),
            "parameters_with_grad": sum(
                parameter.grad is not None for parameter in attention.parameters() if parameter.requires_grad)}
