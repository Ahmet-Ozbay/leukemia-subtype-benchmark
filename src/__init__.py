"""Leukemia Subtype Benchmark package."""

# Load PyTorch runtime before NumPy/MKL libraries to prevent Windows c10.dll initialization conflicts.
import torch as _torch  # noqa: F401
