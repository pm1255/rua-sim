"""PyTorch score-centering loss for sampler/trainer mismatch.

The implementation follows the reference formulation.  The sampler stores a
top-k log-probability head and the sampled token log-probability.  The trainer
uses its full vocabulary logits and reconstructs the sampler tail mass.
"""

from __future__ import annotations

from typing import Any, Callable


def score_centering_loss(
    train_logp: Any,
    samp_logp: Any,
    topk_ids: Any,
    sampled_token: Any,
    samp_token_logp: Any,
    advantage: Any,
    *,
    weight_fn: Callable[[Any], Any] | None = None,
    eps: float = 1e-6,
) -> Any:
    """Return a per-token score-centering policy-gradient loss.

    Inputs use the reference shapes. ``train_logp`` is ``[..., vocab]``.
    ``samp_logp`` and ``topk_ids`` are ``[..., k]``. ``sampled_token`` and
    ``samp_token_logp`` are ``[...]``. The sampled token may be outside the
    stored top-k head.

    Torch is imported lazily so the core package remains usable without a
    training installation.
    """

    if weight_fn is None:
        weight_fn = lambda ratio: ratio
    head_logp = train_logp.gather(-1, topk_ids)
    token_logp = train_logp.gather(-1, sampled_token[..., None])[..., 0]
    p_head, q_head = head_logp.exp(), samp_logp.exp()
    p_tail = (1 - p_head.sum(-1)).clamp_min(eps)
    q_tail = (1 - q_head.sum(-1)).clamp_min(eps)
    rho = q_tail / p_tail
    alpha = rho * weight_fn(1 / rho)
    head_weight = weight_fn((head_logp - samp_logp).exp())
    residual = q_head * head_weight - alpha[..., None] * p_head
    correction = (residual.detach() * head_logp).sum(-1)
    token_weight = weight_fn((token_logp - samp_token_logp).exp())
    return -advantage.detach() * (
        token_weight.detach() * token_logp - correction
    )


def token_mean_loss(token_loss: Any, generated_mask: Any) -> Any:
    """Average a per-token loss over generated tokens only."""

    return (token_loss * generated_mask).sum() / generated_mask.sum().clamp_min(1)

