from __future__ import annotations

from typing import Dict, Iterable, List


class SimpleTokenizer:
    """Character-level tokenizer for simplicity."""

    def __init__(self, text: str | None = None):
        if text is None:
            self.char_to_idx: Dict[str, int] = {}
            self.idx_to_char: Dict[int, str] = {}
            self.vocab_size = 0
            return

        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        self.char_to_idx = {ch: i for i, ch in enumerate(chars)}
        self.idx_to_char = {i: ch for i, ch in enumerate(chars)}
        print(f"Vocabulary size: {self.vocab_size}")
        print(f"Sample vocab: {chars[:20]}")

    @classmethod
    def from_mappings(
        cls,
        char_to_idx: Dict[str, int],
        idx_to_char: Dict[int, str] | None = None,
    ) -> "SimpleTokenizer":
        tok = cls(text=None)
        tok.char_to_idx = dict(char_to_idx)
        tok.idx_to_char = (
            dict(idx_to_char) if idx_to_char is not None else {i: ch for ch, i in char_to_idx.items()}
        )
        tok.vocab_size = len(tok.char_to_idx)
        return tok

    def encode(self, text: str) -> List[int]:
        return [self.char_to_idx[ch] for ch in text if ch in self.char_to_idx]

    def decode(self, indices: Iterable[int]) -> str:
        return "".join([self.idx_to_char[i] for i in indices])

