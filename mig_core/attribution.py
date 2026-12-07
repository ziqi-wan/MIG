from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List

import torch
import torch.nn as nn


@dataclass
class LayerAttributionResult:
    layer_name: str
    attribution: torch.Tensor  # [num_neurons], magnitude = positive + negative
    positive_attribution: torch.Tensor  # [num_neurons]
    negative_attribution: torch.Tensor  # [num_neurons]
    valid_step_count: torch.Tensor  # [num_neurons]
    context_positive_attribution: torch.Tensor | None = None  # [num_neurons]
    context_negative_attribution: torch.Tensor | None = None  # [num_neurons]
    context_valid_step_count: torch.Tensor | None = None  # [num_neurons]


class _LayerCapture:
    def __init__(self, module: nn.Module):
        self.output: torch.Tensor | None = None
        self.hook = module.register_forward_hook(self._hook_fn)

    def _hook_fn(self, module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        self.output = output
        self.output.retain_grad()

    def close(self) -> None:
        self.hook.remove()


class IntegratedGradientAttributor:
    """
    Paper Steps: Attribution Interpolation and Row Attribution.

    The input object is the already assembled ``inputs_embeds`` tensor.  MIG
    uses a zero embedding baseline and midpoint interpolation
    alpha_m=(m+1/2)/M.  At every midpoint, hooks capture the FFN
    down-projection output z, and the row score is computed from the signed
    activation-gradient product z * dF/dz.
    """

    def __init__(self, model: nn.Module, steps: int = 8):
        if steps <= 0:
            raise ValueError(f'IG steps must be positive, got {steps}')
        self.model = model
        self.steps = steps

    def attribute_inputs(
        self,
        inputs_embeds: torch.Tensor,
        score_fn: Callable[[torch.Tensor], torch.Tensor],
        target_layers: List[tuple[str, nn.Module]],
        context_token_weights: List[torch.Tensor] | None = None,
        context_token_weight_fn: Callable[[torch.Tensor], List[torch.Tensor]] | None = None,
    ) -> List[LayerAttributionResult]:
        """
        Args:
            inputs_embeds:
                Final multimodal embedding tensor. Shape: [B, T_full, H]
            score_fn:
                Takes interpolated inputs_embeds and returns a scalar target score.
            target_layers:
                List of (layer_name, layer_module)
        """
        totals_pos = [
            torch.zeros(layer.out_features, device=inputs_embeds.device, dtype=torch.float32)
            for _, layer in target_layers
        ]
        totals_neg = [
            torch.zeros(layer.out_features, device=inputs_embeds.device, dtype=torch.float32)
            for _, layer in target_layers
        ]
        valid_step_counts = [
            torch.zeros(layer.out_features, device=inputs_embeds.device, dtype=torch.int32)
            for _, layer in target_layers
        ]
        totals_ctx_pos = None
        totals_ctx_neg = None
        valid_ctx_step_counts = None
        if context_token_weights is not None and context_token_weight_fn is not None:
            raise ValueError('provide either context_token_weights or context_token_weight_fn, not both')
        if context_token_weights is not None:
            if len(context_token_weights) != len(target_layers):
                raise ValueError(
                    f'context_token_weights must match target_layers: '
                    f'{len(context_token_weights)} != {len(target_layers)}'
                )
        if context_token_weights is not None or context_token_weight_fn is not None:
            totals_ctx_pos = [
                torch.zeros(layer.out_features, device=inputs_embeds.device, dtype=torch.float32)
                for _, layer in target_layers
            ]
            totals_ctx_neg = [
                torch.zeros(layer.out_features, device=inputs_embeds.device, dtype=torch.float32)
                for _, layer in target_layers
            ]
            valid_ctx_step_counts = [
                torch.zeros(layer.out_features, device=inputs_embeds.device, dtype=torch.int32)
                for _, layer in target_layers
            ]

        # Paper Step: midpoint interpolation.  This implements
        # alpha_m=(m+1/2)/M and intentionally excludes alpha=0 and alpha=1.
        alpha_values = (
            torch.arange(self.steps, device=inputs_embeds.device, dtype=torch.float32) + 0.5
        ) / float(self.steps)
        for alpha in alpha_values:
            # Midpoint IG avoids the all-zero baseline point, which is numerically fragile
            # for low-precision transformer backward passes.
            interpolated = inputs_embeds * alpha.to(dtype=inputs_embeds.dtype)
            interpolated.requires_grad_(True)
            captures = [_LayerCapture(layer_module) for _, layer_module in target_layers]
            score = None
            step_context_token_weights = context_token_weights

            try:
                if context_token_weight_fn is not None:
                    # Paper Step: Attention-Guided Context Refinement.
                    # Compute context relevance at the same midpoint as the
                    # corresponding row attribution contribution.
                    step_context_token_weights = context_token_weight_fn(interpolated.detach())
                    if len(step_context_token_weights) != len(target_layers):
                        raise ValueError(
                            f'context_token_weight_fn returned {len(step_context_token_weights)} layers, '
                            f'expected {len(target_layers)}'
                        )
                self.model.zero_grad(set_to_none=True)
                score = score_fn(interpolated)
                if not torch.isfinite(score).all():
                    raise RuntimeError(f'non-finite IG target score at alpha={float(alpha):.6f}')
                score.backward()

                for idx, capture in enumerate(captures):
                    layer_output = capture.output
                    if layer_output is None or layer_output.grad is None:
                        raise RuntimeError('failed to capture target layer outputs for attribution')
                    # Paper Step: row attribution.  layer_output and grad are
                    # [B, T, H] tensors for the down-projection output.  The
                    # signed contribution u=z*dF/dz is later split into
                    # ReLU(u) and ReLU(-u), then averaged over tokens/batch.
                    # Do the attribution product in fp32
                    # so bf16/fp16 overflow does not poison otherwise usable steps.
                    step_attr = layer_output.detach().to(torch.float32) * layer_output.grad.detach().to(torch.float32)
                    pos_attr, neg_attr, step_counts = self._reduce_signed_to_neurons_with_counts(step_attr)
                    valid = torch.isfinite(pos_attr) & torch.isfinite(neg_attr) & (step_counts > 0)
                    totals_pos[idx][valid] += pos_attr[valid]
                    totals_neg[idx][valid] += neg_attr[valid]
                    valid_step_counts[idx][valid] += 1
                    if (
                        totals_ctx_pos is not None
                        and totals_ctx_neg is not None
                        and valid_ctx_step_counts is not None
                    ):
                        ctx_pos_attr, ctx_neg_attr, ctx_step_counts = self._reduce_signed_to_neurons_with_context_counts(
                            step_attr,
                            step_context_token_weights[idx],
                        )
                        ctx_valid = torch.isfinite(ctx_pos_attr) & torch.isfinite(ctx_neg_attr) & (ctx_step_counts > 0)
                        totals_ctx_pos[idx][ctx_valid] += ctx_pos_attr[ctx_valid]
                        totals_ctx_neg[idx][ctx_valid] += ctx_neg_attr[ctx_valid]
                        valid_ctx_step_counts[idx][ctx_valid] += 1
            finally:
                for capture in captures:
                    capture.close()

            del score, interpolated, captures

        results: List[LayerAttributionResult] = []
        for idx, (layer_name, _) in enumerate(target_layers):
            positive = torch.full_like(totals_pos[idx], float('nan'))
            negative = torch.full_like(totals_neg[idx], float('nan'))
            valid = valid_step_counts[idx] > 0
            positive[valid] = totals_pos[idx][valid] / valid_step_counts[idx][valid].to(totals_pos[idx].dtype)
            negative[valid] = totals_neg[idx][valid] / valid_step_counts[idx][valid].to(totals_neg[idx].dtype)
            positive = positive.detach().cpu()
            negative = negative.detach().cpu()
            step_count = valid_step_counts[idx].detach().cpu()
            context_positive = None
            context_negative = None
            context_step_count = None
            if (
                totals_ctx_pos is not None
                and totals_ctx_neg is not None
                and valid_ctx_step_counts is not None
            ):
                context_positive_full = torch.full_like(totals_ctx_pos[idx], float('nan'))
                context_negative_full = torch.full_like(totals_ctx_neg[idx], float('nan'))
                ctx_valid = valid_ctx_step_counts[idx] > 0
                context_positive_full[ctx_valid] = (
                    totals_ctx_pos[idx][ctx_valid]
                    / valid_ctx_step_counts[idx][ctx_valid].to(totals_ctx_pos[idx].dtype)
                )
                context_negative_full[ctx_valid] = (
                    totals_ctx_neg[idx][ctx_valid]
                    / valid_ctx_step_counts[idx][ctx_valid].to(totals_ctx_neg[idx].dtype)
                )
                context_positive = context_positive_full.detach().cpu()
                context_negative = context_negative_full.detach().cpu()
                context_step_count = valid_ctx_step_counts[idx].detach().cpu()
            results.append(
                LayerAttributionResult(
                    layer_name=layer_name,
                    attribution=positive + negative,
                    positive_attribution=positive,
                    negative_attribution=negative,
                    valid_step_count=step_count,
                    context_positive_attribution=context_positive,
                    context_negative_attribution=context_negative,
                    context_valid_step_count=context_step_count,
                )
            )
        return results

    @staticmethod
    def _reduce_signed_to_neurons_with_counts(attr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Reduce attribution tensor to positive/negative [num_neurons] vectors.

        Supported shapes:
        - [B, T, H]
        - [B, H]
        """
        if attr.dim() == 3:
            values = attr.to(torch.float32).reshape(-1, attr.size(-1))
        elif attr.dim() == 2:
            values = attr.to(torch.float32)
        else:
            raise ValueError(f'Unsupported attribution shape: {attr.shape}')

        finite_mask = torch.isfinite(values)
        pos_reduced = torch.full((values.size(-1),), float('nan'), device=values.device, dtype=values.dtype)
        neg_reduced = torch.full((values.size(-1),), float('nan'), device=values.device, dtype=values.dtype)
        valid = finite_mask.all(dim=0)
        if valid.any():
            valid_values = values[:, valid]
            # Paper Step: signed aggregation.  Positive and negative
            # evidence are kept separately in the result; their sum is
            # the magnitude score used by the selection stage.
            pos_reduced[valid] = torch.relu(valid_values).mean(dim=0)
            neg_reduced[valid] = torch.relu(-valid_values).mean(dim=0)
        step_counts = valid.to(dtype=torch.int32)
        return pos_reduced, neg_reduced, step_counts

    @staticmethod
    def _reduce_signed_to_neurons(attr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pos_reduced, neg_reduced, _ = IntegratedGradientAttributor._reduce_signed_to_neurons_with_counts(attr)
        return pos_reduced, neg_reduced

    @staticmethod
    def _reduce_signed_to_neurons_with_context_counts(
        attr: torch.Tensor,
        token_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if attr.dim() != 3:
            raise ValueError(f'Context reduction expects [B, T, H], got {attr.shape}')

        values = attr.to(torch.float32)
        if token_weights.dim() == 1:
            token_weights = token_weights.unsqueeze(0)
        if token_weights.shape != values.shape[:2]:
            raise ValueError(
                f'token_weights must have shape [B, T], got {token_weights.shape} for attr {attr.shape}'
            )

        finite_mask = torch.isfinite(values)
        weight_tensor = token_weights.to(dtype=values.dtype, device=values.device).unsqueeze(-1)
        safe_weights = torch.where(
            torch.isfinite(weight_tensor) & (weight_tensor > 0),
            weight_tensor,
            torch.zeros_like(weight_tensor),
        )
        weighted_tokens = safe_weights > 0
        invalid_weighted_tokens = (weighted_tokens & ~finite_mask).any(dim=1)
        safe_values = torch.where(finite_mask, values, torch.zeros_like(values))

        pos_values = torch.relu(safe_values)
        neg_values = torch.relu(-safe_values)
        pos_weighted = (pos_values * safe_weights).sum(dim=1)
        neg_weighted = (neg_values * safe_weights).sum(dim=1)
        denom = safe_weights.sum(dim=1)

        sample_pos = torch.full_like(pos_weighted, float('nan'))
        sample_neg = torch.full_like(neg_weighted, float('nan'))
        valid_sample = (denom > 0) & ~invalid_weighted_tokens
        sample_pos = torch.where(valid_sample, pos_weighted / denom.clamp_min(1e-12), sample_pos)
        sample_neg = torch.where(valid_sample, neg_weighted / denom.clamp_min(1e-12), sample_neg)

        valid = torch.isfinite(sample_pos) & torch.isfinite(sample_neg)
        counts = valid.sum(dim=0)
        reduced_pos = torch.full((values.size(-1),), float('nan'), device=values.device, dtype=values.dtype)
        reduced_neg = torch.full((values.size(-1),), float('nan'), device=values.device, dtype=values.dtype)
        step_counts = torch.zeros((values.size(-1),), device=values.device, dtype=torch.int32)
        if counts.any():
            safe_sample_pos = torch.where(valid, sample_pos, torch.zeros_like(sample_pos))
            safe_sample_neg = torch.where(valid, sample_neg, torch.zeros_like(sample_neg))
            valid_neurons = counts > 0
            reduced_pos[valid_neurons] = safe_sample_pos[:, valid_neurons].sum(dim=0) / counts[valid_neurons].to(values.dtype)
            reduced_neg[valid_neurons] = safe_sample_neg[:, valid_neurons].sum(dim=0) / counts[valid_neurons].to(values.dtype)
            step_counts[valid_neurons] = 1
        return reduced_pos, reduced_neg, step_counts

    @staticmethod
    def _reduce_signed_to_neurons_with_context(
        attr: torch.Tensor,
        token_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positive, negative, _ = IntegratedGradientAttributor._reduce_signed_to_neurons_with_context_counts(
            attr,
            token_weights,
        )
        return positive, negative


def gather_answer_log_probs(
    logits: torch.Tensor,
    labels: torch.Tensor,
    answer_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Gather teacher-forcing log-probs on answer tokens only.

    Shapes:
        logits: [B, T, V]
        labels: [B, T]
        answer_mask: [B, T]
    """
    # Shift by one step to align next-token logits with teacher-forcing labels.
    # Run the vocabulary-softmax path in fp32 to avoid low-precision instability
    # during attribution-time backward passes.
    shift_logits = logits[:, :-1, :].to(torch.float32)
    shift_labels = labels[:, 1:]
    shift_answer_mask = answer_mask[:, 1:].to(dtype=torch.bool)

    log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)  # [B, T-1, V]
    safe_labels = shift_labels.masked_fill(~shift_answer_mask, 0)
    gathered = log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    return gathered * shift_answer_mask


def mean_answer_log_prob(
    logits: torch.Tensor,
    labels: torch.Tensor,
    answer_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Compute the mean teacher-forcing log-probability over answer tokens only.

    Shapes:
        logits: [B, T, V]
        labels: [B, T]
        answer_mask: [B, T]
    """
    token_log_probs = gather_answer_log_probs(logits=logits, labels=labels, answer_mask=answer_mask)
    valid_mask = answer_mask[:, 1:].to(dtype=torch.bool)
    valid_count = valid_mask.sum()
    if valid_count.item() == 0:
        raise ValueError('answer_mask does not contain any valid answer tokens')
    return token_log_probs.sum() / valid_count


def context_weights(score, attentions, answer_mask, attention_mask):
    """Compute token weights from differentiable post-softmax attention maps.

    score and attentions come from the same forward pass. Masks are aligned
    with the assembled decoder sequence, including any visual prefix.
    """
    gradients = torch.autograd.grad(score, attentions)
    queries = answer_mask[:, 1:].bool()
    counts = queries.sum(dim=1)
    if (counts == 0).any():
        raise ValueError('at least one answer prediction is required per sample')
    weights = []
    for attention, gradient in zip(attentions, gradients):
        relevance = torch.relu(attention[:, :, :-1].float() * gradient[:, :, :-1].float())
        relevance = relevance * queries[:, None, :, None]
        per_head = relevance.sum(dim=2) / counts[:, None, None]
        per_token = per_head.mean(dim=1) * attention_mask.bool()
        mass = per_token.sum(dim=1, keepdim=True)
        if (mass <= 0).any():
            raise ValueError('no positive context relevance for a sample')
        weights.append((per_token / mass).detach())
    return weights
