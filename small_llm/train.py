from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data import download_text_data, clean_text
from .dataset import TextDataset
from .model import SmallLLM
from .tokenizer import SimpleTokenizer


def train_model(
    model: SmallLLM,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int = 10,
    grad_accum_steps: int = 1,
    use_amp: bool = True,
) -> SmallLLM:
    """Train with optional gradient accumulation and mixed precision."""
    model.train()
    criterion = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp and device.type == "cuda")

    global_step = 0
    for epoch in range(epochs):
        total_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for batch_idx, (x, y) in enumerate(train_loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=use_amp and device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
                # Normalize for gradient accumulation
                loss = loss / max(1, grad_accum_steps)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (batch_idx + 1) % max(1, grad_accum_steps) == 0:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

            total_loss += loss.item() * max(1, grad_accum_steps)

            if (batch_idx + 1) % 100 == 0:
                print(
                    f"Epoch {epoch+1}/{epochs}, Batch {batch_idx+1}/{len(train_loader)}, Loss: {loss.item() * max(1, grad_accum_steps):.4f}"
                )

        avg_loss = total_loss / max(1, len(train_loader))
        print(f"Epoch {epoch+1}/{epochs} completed. Average Loss: {avg_loss:.4f}\n")
    return model


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train a small character-level Transformer (Small LLM)")
    parser.add_argument("--seq-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--prompt", type=str, default="The ")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--save-path", type=Path, default=Path("models/small_llm.pth"))
    parser.add_argument("--grad-accum-steps", type=int, default=1, help="Accumulate this many steps before optimizer step")
    parser.add_argument("--no-amp", action="store_true", help="Disable automatic mixed precision even on CUDA")
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")

    print("Downloading data...")
    raw_text = download_text_data()
    text = clean_text(raw_text)
    print(f"\nTotal characters: {len(text)}\n")

    print("Creating tokenizer...")
    tokenizer = SimpleTokenizer(text)
    tokens = tokenizer.encode(text)
    print(f"Total tokens: {len(tokens)}\n")

    print("Creating dataset...")
    dataset = TextDataset(tokens, args.seq_length)
    train_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    print(f"Number of batches: {len(train_loader)}\n")

    print("Creating model...")
    model = SmallLLM(
        vocab_size=tokenizer.vocab_size,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        d_ff=args.d_ff,
        max_seq_len=args.seq_length,
        dropout=args.dropout,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}\n")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    print("Starting training...")
    model = train_model(
        model,
        train_loader,
        optimizer,
        device,
        epochs=args.epochs,
        grad_accum_steps=args.grad_accum_steps,
        use_amp=(not args.no_amp),
    )

    print("\n" + "=" * 50)
    print("GENERATING SAMPLE TEXT")
    print("=" * 50)
    input_ids = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long).to(device)
    generated = model.generate(
        input_ids, max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_k=args.top_k
    )
    generated_text = tokenizer.decode(generated[0].tolist())
    print(f"\nPrompt: '{args.prompt}'")
    print(f"Generated: '{generated_text}'")

    args.save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "tokenizer_char_to_idx": tokenizer.char_to_idx,
            "tokenizer_idx_to_char": tokenizer.idx_to_char,
            "config": {
                "vocab_size": tokenizer.vocab_size,
                "d_model": args.d_model,
                "num_heads": args.num_heads,
                "num_layers": args.num_layers,
                "d_ff": args.d_ff,
                "max_seq_len": args.seq_length,
                "dropout": args.dropout,
            },
        },
        str(args.save_path),
    )
    print(f"\nModel saved to '{args.save_path}'")


if __name__ == "__main__":
    main()
