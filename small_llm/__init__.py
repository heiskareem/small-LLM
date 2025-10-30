"""Small LLM: a minimal character-level Transformer.

Exposes core classes and utilities for training and generation.
"""

from .tokenizer import SimpleTokenizer
from .dataset import TextDataset
from .model import SmallLLM
from .train import train_model

__all__ = [
    "SimpleTokenizer",
    "TextDataset",
    "SmallLLM",
    "train_model",
]

