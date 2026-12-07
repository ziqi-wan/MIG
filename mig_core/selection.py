"""Layer-balanced selection from aggregated text and image–text attribution maps."""

import math

import numpy as np

LOW_BASE_WEIGHT = 0.7
LOW_CONTEXT_WEIGHT = 0.3


def min_max_normalize_per_layer(scores: np.ndarray) -> np.ndarray:
    if scores.ndim != 2:
        raise ValueError(f'expected [L, H] matrix, got {scores.shape}')
    values = np.asarray(scores, dtype=np.float64)
    output = np.full_like(values, np.nan, dtype=np.float64)
    for layer_idx in range(values.shape[0]):
        layer = values[layer_idx]
        finite_mask = np.isfinite(layer)
        if not finite_mask.any():
            continue
        finite_values = layer[finite_mask]
        layer_min = float(np.min(finite_values))
        layer_max = float(np.max(finite_values))
        denom = layer_max - layer_min
        if denom <= 0:
            output[layer_idx, finite_mask] = 0.0
        else:
            output[layer_idx, finite_mask] = (layer[finite_mask] - layer_min) / denom
    return output


def fuse_modal_scores(
    text_scores: np.ndarray,
    mm_scores: np.ndarray,
    lambda_text: float,
    lambda_mm: float,
) -> np.ndarray:
    norm_text = min_max_normalize_per_layer(text_scores)
    norm_mm = min_max_normalize_per_layer(mm_scores)
    fused = np.full_like(norm_text, np.nan, dtype=np.float64)
    valid_text = np.isfinite(norm_text)
    valid_mm = np.isfinite(norm_mm)
    both_valid = valid_text & valid_mm
    text_only = valid_text & ~valid_mm
    mm_only = valid_mm & ~valid_text
    fused[both_valid] = lambda_text * norm_text[both_valid] + lambda_mm * norm_mm[both_valid]
    fused[text_only] = norm_text[text_only]
    fused[mm_only] = norm_mm[mm_only]
    return fused


def fuse_valid_step_counts(
    text_scores: np.ndarray,
    mm_scores: np.ndarray,
    text_counts: np.ndarray,
    mm_counts: np.ndarray,
) -> np.ndarray:
    output = np.full_like(text_counts, np.nan, dtype=np.float64)
    valid_text = np.isfinite(text_scores) & np.isfinite(text_counts)
    valid_mm = np.isfinite(mm_scores) & np.isfinite(mm_counts)
    both_valid = valid_text & valid_mm
    text_only = valid_text & ~valid_mm
    mm_only = valid_mm & ~valid_text
    output[both_valid] = np.minimum(text_counts[both_valid], mm_counts[both_valid])
    output[text_only] = text_counts[text_only]
    output[mm_only] = mm_counts[mm_only]
    return output


def ranknorm_avg(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f'ranknorm_avg expects a 1D array, got {values.shape}')
    finite_mask = np.isfinite(values)
    if not finite_mask.all():
        raise ValueError('ranknorm_avg requires finite candidate values')
    if values.size == 0:
        return np.zeros(0, dtype=np.float64)

    order = np.argsort(values, kind='stable')
    sorted_values = values[order]
    ranks = np.empty_like(sorted_values, dtype=np.float64)

    start = 0
    while start < sorted_values.size:
        end = start + 1
        while end < sorted_values.size and sorted_values[end] == sorted_values[start]:
            end += 1
        avg_rank = 0.5 * (start + end - 1)
        ranks[start:end] = avg_rank
        start = end

    if sorted_values.size == 1:
        normalized = np.zeros_like(ranks)
    else:
        normalized = ranks / float(sorted_values.size - 1)

    output = np.empty_like(normalized)
    output[order] = normalized
    return output


def _order_low_candidates(
    candidate_indices: np.ndarray,
    base_values: np.ndarray,
    context_values: np.ndarray,
    rank_fn=ranknorm_avg,
) -> list[int]:
    if candidate_indices.size == 0:
        return []
    base_rank = rank_fn(base_values[candidate_indices])
    context_rank = rank_fn(context_values[candidate_indices])
    low_scores = LOW_BASE_WEIGHT * base_rank + LOW_CONTEXT_WEIGHT * context_rank
    ordered = sorted(
        zip(candidate_indices.tolist(), low_scores.tolist()),
        key=lambda item: (item[1], float(base_values[item[0]]), int(item[0])),
    )
    return [idx for idx, _ in ordered]


def ranknorm_stable(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError('ranknorm requires finite values')
    if values.size <= 1:
        return np.zeros_like(values, dtype=np.float64)
    order = np.argsort(values, kind='stable')
    ranks = np.empty(values.size, dtype=np.float64)
    ranks[order] = np.arange(values.size, dtype=np.float64)
    return ranks / float(values.size - 1)


def select_rows(base, context, base_counts, context_counts, quota=10, ig_steps=8, *, rank_fn=ranknorm_avg):
    """Select low-importance output rows. All arrays have shape [layers, rows]."""
    base, context, base_counts, context_counts = (
        np.asarray(matrix, dtype=np.float64)
        for matrix in (base, context, base_counts, context_counts)
    )
    if base.ndim != 2 or not all(matrix.shape == base.shape for matrix in (context, base_counts, context_counts)):
        raise ValueError('expected four matrices of the same [layers, rows] shape')
    if not base.size or not 0 < quota <= 100 or ig_steps <= 0:
        raise ValueError('expected nonempty scores, a positive quota up to 100, and positive ig_steps')
    n_layers, width = base.shape
    budget = int(n_layers * width * quota / 100.0)
    per_layer, extra = divmod(budget, n_layers)
    result = []
    for layer in range(n_layers):
        k = per_layer + int(layer < extra)
        valid = np.flatnonzero(np.isfinite(base[layer]))
        order = np.argsort(base[layer, valid], kind='stable')
        pool = valid[order[:3 * k]]
        counts = np.minimum(base_counts[layer, pool], context_counts[layer, pool])
        if len(pool) < 3 * k or not np.isfinite(context[layer, pool]).all():
            raise ValueError(f'layer {layer}: insufficient finite candidates')
        if not (np.isfinite(counts) & (counts >= math.ceil(ig_steps / 2))).all():
            raise ValueError(f'layer {layer}: insufficient valid attribution steps')
        ranked = _order_low_candidates(pool, base[layer], context[layer], rank_fn)
        result.append(sorted(ranked[:k]))
    return result
