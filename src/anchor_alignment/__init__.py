"""Paired-anchor rigid alignment; diagnostics do not imply identification."""

from .core import Alignment, fit, weighted_mse

__all__ = ["Alignment", "fit", "weighted_mse"]
