"""Pytest configuration ensuring Windows PyTorch/CUDA DLLs load prior to MKL/NumPy."""

import torch as _torch  # noqa: F401
