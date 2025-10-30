from typing import Tuple

import torch
from torch.utils.data import Dataset


class TextDataset(Dataset):
    """Dataset for language modeling with next-token prediction."""

    def __init__(self, tokens: list[int], seq_length: int):
        self.tokens = tokens
        self.seq_length = seq_length

    def __len__(self) -> int:
        return max(0, len(self.tokens) - self.seq_length)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.tensor(self.tokens[idx : idx + self.seq_length], dtype=torch.long)
        y = torch.tensor(self.tokens[idx + 1 : idx + self.seq_length + 1], dtype=torch.long)
        return x, y

