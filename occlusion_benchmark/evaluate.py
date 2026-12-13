# SPDX-License-Identifier: MIT
"""Shared H36M evaluation for the corrected protocol."""

import numpy as np


def pa_errors(pred, gt):
    p = pred - pred.mean(axis=1, keepdims=True)
    g = gt - gt.mean(axis=1, keepdims=True)
    denominator = (p*p).sum(axis=(1, 2))
    finite_scale = (denominator > 1e-16) & ((g*g).sum(axis=(1, 2)) > 1e-16)
    aligned = np.broadcast_to(gt.mean(axis=1, keepdims=True), gt.shape).copy()
    a = p[finite_scale]
    b = g[finite_scale]
    u, singular, vt = np.linalg.svd(a.transpose(0, 2, 1) @ b)
    orientation = np.where(np.linalg.det(u @ vt) < 0, -1, 1)
    u[..., -1] *= orientation[:, None]
    singular[..., -1] *= orientation
    scale = singular.sum(axis=1) / denominator[finite_scale]
    aligned[finite_scale] += scale[:, None, None] * (a @ (u @ vt))
    return np.linalg.norm(aligned - gt, axis=-1)


def metrics(pred, gt, reconstructed=None):
    pred, gt = np.asarray(pred, dtype=np.float64), np.asarray(gt, dtype=np.float64)
    assert pred.shape == gt.shape and pred.ndim == 3 and pred.shape[-1] == 3
    assert len(gt) and np.isfinite(pred).all() and np.isfinite(gt).all()
    error = np.linalg.norm(pred-gt, axis=-1)
    relative = np.linalg.norm((pred-pred[:, :1]) - (gt-gt[:, :1]), axis=-1)
    result = {
        "samples": len(pred),
        "MPJPE": float(error.mean()),
        "PA_MPJPE": float(pa_errors(pred, gt).mean()),
        "Rel_MPJPE": float(relative.mean()),
        "PCK_150": float(100 * (relative < 150).mean()),
    }
    if reconstructed is not None:
        for name, mask in (("triangulated", reconstructed), ("completed", ~reconstructed)):
            result[f"{name}_joints"] = int(mask.sum())
            result[f"{name}_MPJPE"] = float(error[mask].mean()) if mask.any() else None
    return result
