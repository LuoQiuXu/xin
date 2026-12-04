"""Runtime checks for the fixed-data DaSC reproduction."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import torch
import torchvision


def lock_fp32():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    fp32_settings()


def fp32_settings():
    matmul_precision = getattr(torch, "get_float32_matmul_precision", lambda: None)()
    settings = {
        "amp": torch.is_autocast_enabled("cuda") or torch.is_autocast_enabled("cpu"),
        "grad_scaler_used": False,
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": matmul_precision,
        "default_dtype": str(torch.get_default_dtype()),
    }
    if (settings["amp"] or settings["cuda_matmul_allow_tf32"] or settings["cudnn_allow_tf32"]
            or matmul_precision not in (None, "highest") or torch.get_default_dtype() != torch.float32):
        raise RuntimeError(f"DaSC requires runtime FP32 with AMP and TF32 off: {settings}")
    return settings


def require_fp32(**tensors):
    unexpected = {name: str(value.dtype) for name, value in tensors.items() if value.dtype != torch.float32}
    if unexpected or torch.is_autocast_enabled("cuda") or torch.is_autocast_enabled("cpu"):
        raise RuntimeError(f"DaSC FP32 check failed: {unexpected}, autocast must remain disabled")


def precision_environment(device, models):
    for model in models:
        require_fp32(**dict(model.named_parameters()))
    return {
        **fp32_settings(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda": torch.version.cuda,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "model_parameter_dtypes": [[str(dtype) for dtype in sorted(
            {parameter.dtype for parameter in model.parameters()}, key=str
        )] for model in models],
    }


def normalize_gmm_input(losses, labels, num_classes):
    if not np.issubdtype(labels.dtype, np.integer) or labels.ndim != 1 or losses.shape != (labels.size, 1):
        raise RuntimeError("DaCC GMM scores must contain exactly one scalar per observed label")
    if np.any((labels < 0) | (labels >= num_classes)):
        raise RuntimeError("DaCC has out-of-range observed labels")
    counts = np.bincount(labels, minlength=num_classes)
    invalid = labels[~np.isfinite(losses[:, 0])]
    if invalid.size:
        details = [(int(i), int(counts[i])) for i in np.unique(invalid)]
        raise RuntimeError(f"DaCC GMM has nonfinite scores for (class, observed count) {details}")
    insufficient = [(int(i), int(counts[i])) for i in np.flatnonzero(counts < 2)]
    if insufficient:
        raise RuntimeError(f"DaCC two-component GMM needs at least two samples for (class, observed count) {insufficient}")
    low, high = losses.min(), losses.max()
    if high == low:
        raise RuntimeError(f"DaCC GMM normalization has max == min ({low}); observed counts={counts.tolist()}")
    normalized = (losses - low) / (high - low)
    if not np.isfinite(normalized).all():
        raise RuntimeError(f"DaCC GMM normalized inputs are nonfinite: min={low}, max={high}")
    return normalized, {"raw_min": float(low), "raw_max": float(high), "observed_class_counts": counts.tolist()}


def check_gmm_selection(labels, selected, probabilities, threshold, num_classes):
    if probabilities.shape != labels.shape or not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0) | (probabilities > 1)
    ):
        raise RuntimeError(f"Invalid GMM probability vector {probabilities.shape}, expected {labels.shape} in [0, 1]")
    expected = np.flatnonzero(probabilities > threshold)
    if not np.array_equal(selected, expected):
        raise RuntimeError("DaCC selected positions differ from the full-subset probability mask")
    if not 0 < selected.size < labels.size:
        raise RuntimeError(f"DaCC co-training split is empty: selected={selected.size}, total={labels.size}")
    counts = np.bincount(labels[selected], minlength=num_classes)
    return {
        "probability_count": int(probabilities.size),
        "probability_min": float(probabilities.min()),
        "probability_max": float(probabilities.max()),
        "selected_count": int(selected.size),
        "unlabeled_count": int(labels.size - selected.size),
        "selected_class_counts": counts.tolist(),
        "zero_selected_class_ids": np.flatnonzero(counts == 0).tolist(),
    }


def model_state_sha256(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def step_components(losses):
    require_fp32(**losses)
    values = {name: float(tensor.detach()) for name, tensor in losses.items()}
    if not all(np.isfinite(value) for value in values.values()):
        raise RuntimeError(f"Nonfinite DaSC smoke loss components: {values}")
    return values


def check_smoke_gradients(model):
    gradients = {name: p.grad for name, p in model.named_parameters() if p.requires_grad}
    missing = [name for name, grad in gradients.items() if grad is None]
    if missing:
        raise RuntimeError(f"Missing trainable DaSC smoke gradients: {missing}")
    require_fp32(**gradients)
    finite = torch.stack([grad.isfinite().all() for grad in gradients.values()]).tolist()
    bad = [name for name, ok in zip(gradients, finite) if not ok]
    if bad:
        raise RuntimeError(f"Nonfinite DaSC smoke gradients: {bad}")
    return len(gradients)
