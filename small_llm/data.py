import re
from typing import List

import requests


def download_text_data(urls: List[str] | None = None, timeout: int = 30) -> str:
    """Download sample text data from public sources.

    Defaults to two Project Gutenberg texts.
    """
    if urls is None:
        urls = [
            "https://www.gutenberg.org/cache/epub/1342/pg1342.txt",
            "https://www.gutenberg.org/files/11/11-0.txt",
        ]

    texts: list[str] = []
    for url in urls:
        try:
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            texts.append(resp.text)
            print(f"Downloaded: {url}")
        except Exception as e:
            print(f"Error downloading {url}: {e}")

    return " ".join(texts)


def clean_text(text: str) -> str:
    """Basic text cleaning to strip Gutenberg headers/footers and collapse whitespace."""
    lines = text.split("\n")
    start_idx = 0
    end_idx = len(lines)

    for i, line in enumerate(lines):
        if "*** START OF" in line:
            start_idx = i + 1
            break

    for i in range(len(lines) - 1, -1, -1):
        if "*** END OF" in lines[i]:
            end_idx = i
            break

    text = "\n".join(lines[start_idx:end_idx])
    text = re.sub(r"\s+", " ", text)
    return text.strip()

