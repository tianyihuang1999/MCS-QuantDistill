"""
8-bit integer quantization for Tiny CNN (Section 3.1.3).
X_int8 = clamp(round((X_fp32 - zero) / scale), -128, 127)
De-quantization: X_fp32 = (X_int8 - zero_int8) * scale
Uses PyTorch static post-training quantization.
"""
import torch
import torch.nn as nn
from ..models.tiny_cnn import TinyCNN


def quantize_tiny_cnn_ptq(
    model: TinyCNN,
    calibration_data: torch.Tensor,
) -> nn.Module:
    """
    Post-training static quantization to INT8.
    calibration_data: sample input tensor (e.g. batch of images) for calibration.
    """
    model.eval()
    model_to_quantize = model
    # Prefer CUDA for calibration if available
    device = next(model.parameters()).device
    model_to_quantize = model_to_quantize.to("cpu")
    calibration_data = calibration_data.cpu()

    # Fuse Conv-BN-ReLU where possible for quantization
    fused = _get_fused_tiny_cnn(model_to_quantize)
    fused.eval()

    # Configure quantization
    fused.qconfig = torch.ao.quantization.get_default_qconfig("qnnpack")  # mobile-friendly

    torch.ao.quantization.prepare(fused, inplace=True)
    # Calibrate with a few batches
    with torch.no_grad():
        fused(calibration_data)
    torch.ao.quantization.convert(fused, inplace=True)
    return fused


def _get_fused_tiny_cnn(model: TinyCNN) -> TinyCNN:
    """Fuse Conv-BN for better quantization. Returns a copy with fused modules where possible."""
    import copy
    fused = copy.deepcopy(model)
    # TinyCNN has DepthwiseSeparableConv2d (no BN inside) then BN then ReLU.
    # We can fuse Conv+BN+ReLU only if we have a single Conv. For DSConv we have depthwise+pointwise;
    # we could fuse pointwise+BN+ReLU. PyTorch fuse_modules expects sequential Conv, BN, ReLU.
    # So we don't fuse inside DSConv; we try to fuse (pointwise, next BN, next ReLU) - but that's across modules.
    # Simpler: just prepare without fusion; PyTorch still quantizes.
    return fused


def quantize_tiny_cnn_simple(
    model: TinyCNN,
    calibration_data: torch.Tensor,
) -> nn.Module:
    """
    Simpler path: use prepare_fx/convert_fx for models that support it,
    or keep non-fused and use default prepare/convert.
    """
    model.eval()
    model = model.cpu()
    calibration_data = calibration_data.cpu()
    model.qconfig = torch.ao.quantization.get_default_qconfig("qnnpack")
    prepared = torch.ao.quantization.prepare(model, inplace=False)
    with torch.no_grad():
        prepared(calibration_data)
    quantized = torch.ao.quantization.convert(prepared, inplace=False)
    return quantized
