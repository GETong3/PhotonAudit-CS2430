"""BF16 input decoding and row-wise scaling for the receiver."""
import numpy as np


def bf16(bits):
    if bits.dtype != np.uint16:
        raise ValueError("capture must contain BF16 bit patterns")
    return (bits.astype(np.uint32) << 16).view(np.float32)


def normalized(values, levels):
    scale = np.max(np.abs(values), axis=-1, keepdims=True)
    return np.rint(values / np.where(scale == 0, 1., scale) * levels) / levels, scale
