"""Exponential with an exact-zero incoming derivative convention at overflow."""
import torch


class _ZeroGradientExp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        result = torch.exp(value)
        ctx.save_for_backward(result)
        return result

    @staticmethod
    def backward(ctx, incoming):
        (result,) = ctx.saved_tensors
        # An unused prediction contributes zero. Do not compute 0 * Inf and
        # contaminate gradients of shared parameters with NaN. Active overflow
        # stays nonfinite so the strict optimizer hook still rejects it.
        active = incoming != 0
        gradient = torch.zeros_like(incoming)
        gradient[active] = incoming[active] * result[active]
        return gradient


def zero_gradient_exp(value):
    """Keep exp's forward values; return zero for exactly zero upstream grads.

    This does not clip logits, suppress nonzero invalid derivatives, or make
    overflowed predictions finite. Pair with strict finite optimizer checks.
    """
    return _ZeroGradientExp.apply(value)
