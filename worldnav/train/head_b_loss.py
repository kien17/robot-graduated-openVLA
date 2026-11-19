"""Differentiable, metric-aware losses for Head B (no heavy imports at top)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def metric_aware_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    valid: torch.Tensor,
    step_weight: float = 1.0,
    length_weight: float = 0.5,
    heading_weight: float = 0.5,
    over_multiplier: float = 2.5,
) -> dict:
    """Extra terms mirroring the official score.

    pred, gt: (B, Q, 3) normalized poses after the origin; valid: (B, Q).
    - step: SmoothL1 on consecutive pose deltas (RPE / curve shape).
    - length: asymmetric route-length error; over-length is weighted more,
      because FullRouteFidelity multiplies by min(1, L_ref / L_pred).
    - heading: 1 - cos(yaw error), the smooth proxy for heading fidelity.
    """
    pred = pred.float()
    gt = gt.float()
    valid = valid.float()
    batch = pred.shape[0]
    origin = pred.new_zeros((batch, 1, 3))
    pred_path = torch.cat([origin, pred], dim=1)
    gt_path = torch.cat([origin, gt], dim=1)
    pred_delta = pred_path[:, 1:] - pred_path[:, :-1]
    gt_delta = gt_path[:, 1:] - gt_path[:, :-1]
    count = valid.sum().clamp(min=1.0)

    step = F.smooth_l1_loss(pred_delta, gt_delta, reduction="none").mean(-1)
    step_loss = (step * valid).sum() / count

    pred_len = (
        torch.sqrt((pred_delta[..., :2] ** 2).sum(-1) + 1e-8) * valid
    ).sum(1)
    gt_len = (
        torch.sqrt((gt_delta[..., :2] ** 2).sum(-1) + 1e-8) * valid
    ).sum(1)
    denom = gt_len.clamp(min=1.0)
    over = F.relu(pred_len - gt_len) / denom
    under = F.relu(gt_len - pred_len) / denom
    length_loss = (over_multiplier * over + under).mean()

    heading = (1.0 - torch.cos(pred[..., 2] - gt[..., 2])) * valid
    heading_loss = heading.sum() / count

    total = (
        step_weight * step_loss
        + length_weight * length_loss
        + heading_weight * heading_loss
    )
    return {
        "total": total,
        "step": step_loss.detach(),
        "length": length_loss.detach(),
        "heading": heading_loss.detach(),
    }


def action_frame_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    valid: torch.Tensor,
    endpoint_weight: float = 1.0,
) -> dict:
    """Local action consistency and endpoint loss.

    The predicted path is rotated into the frame of its previous pose so that
    each step is compared as an action (forward, lateral, yaw).  The final
    valid pose is also supervised directly to anchor the route endpoint.
    """
    pred = pred.float()
    gt = gt.float()
    valid = valid.float()
    batch = pred.shape[0]
    origin = pred.new_zeros((batch, 1, 3))
    pred_path = torch.cat([origin, pred], dim=1)
    gt_path = torch.cat([origin, gt], dim=1)
    pred_delta = pred_path[:, 1:] - pred_path[:, :-1]
    gt_delta = gt_path[:, 1:] - gt_path[:, :-1]

    def _to_action(delta: torch.Tensor, prev_yaw: torch.Tensor) -> torch.Tensor:
        cos_yaw = torch.cos(prev_yaw)
        sin_yaw = torch.sin(prev_yaw)
        dx = cos_yaw * delta[..., 0] + sin_yaw * delta[..., 1]
        dy = -sin_yaw * delta[..., 0] + cos_yaw * delta[..., 1]
        return torch.stack([dx, dy, delta[..., 2]], dim=-1)

    pred_action = _to_action(pred_delta, pred_path[:, :-1, 2])
    gt_action = _to_action(gt_delta, gt_path[:, :-1, 2])
    action = F.smooth_l1_loss(pred_action, gt_action, reduction="none").mean(-1)
    action_loss = (action * valid).sum() / valid.sum().clamp(min=1.0)

    lengths = valid.sum(1).long()
    endpoint_valid = (lengths > 0).float()
    last_index = (lengths - 1).clamp(min=0)
    row_index = torch.arange(batch, device=pred.device)
    endpoint = F.smooth_l1_loss(
        pred[row_index, last_index, :2],
        gt[row_index, last_index, :2],
        reduction="none",
    ).mean(-1)
    endpoint_loss = (
        endpoint * endpoint_valid
    ).sum() / endpoint_valid.sum().clamp(min=1.0)

    total = action_loss + endpoint_weight * endpoint_loss
    return {
        "total": total,
        "action": action_loss.detach(),
        "endpoint": endpoint_loss.detach(),
    }


def frf_proxy_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    valid: torch.Tensor,
    beta: float = 4.0,
) -> dict:
    """Differentiable proxy for Full-Route Fidelity (span-normalized max error).

    Approximates ``max_t ||p_t - g_t||_2 / span(g)`` with a smooth LogSumExp
    over valid steps so worst-case trajectory kinks are penalized directly.
    """
    pred = pred.float()
    gt = gt.float()
    valid = valid.float()
    dists = torch.sqrt(((pred[..., :2] - gt[..., :2]) ** 2).sum(-1) + 1e-8)
    gt_radii = torch.sqrt((gt[..., :2] ** 2).sum(-1) + 1e-8) * valid
    span = gt_radii.max(dim=1).values.clamp(min=1.0)

    has_valid = valid.sum(dim=1) > 0
    neg_inf = torch.full_like(dists, -1e4)
    masked_scaled = torch.where(valid > 0.5, beta * dists, neg_inf)
    soft_max_dist = torch.logsumexp(masked_scaled, dim=1) / float(beta)
    norm_err = soft_max_dist / span
    if has_valid.any():
        loss = norm_err[has_valid].mean()
    else:
        loss = pred.new_zeros(())
    return {
        "total": loss,
        "frf_proxy": loss.detach(),
    }
