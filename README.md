# small-LLM

Minimal character-level Transformer (a “small LLM”) you can train locally on classic public-domain books. It downloads sample data, builds a simple tokenizer, trains a compact Transformer, and generates text.

**What’s inside**
- Character-level tokenizer and dataset
- Causal Transformer with multi-head attention
- Train loop with AdamW and gradient clipping
- Checkpoint save/load and text generation

**Project layout**
- `small_llm/data.py`: download and clean datasets
- `small_llm/tokenizer.py`: `SimpleTokenizer` (char-level)
- `small_llm/dataset.py`: `TextDataset` (next-token)
- `small_llm/model.py`: `SmallLLM` Transformer model
- `small_llm/train.py`: training entrypoint and loop
- `small_llm/generate.py`: load checkpoint and generate

## Install

Prereqs: Python 3.10+ recommended.

- Create and activate a virtual environment (optional but recommended).
- Install dependencies:

CPU (default):
```
pip install -r requirements.txt
```

NVIDIA GPU (optional):
```
pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio
pip install -r requirements.txt
```

## Train

Runs a short training session on two public books (Pride and Prejudice, Alice in Wonderland), then generates a sample.

```
python -m small_llm.train --epochs 5 --seq-length 128 --batch-size 32
```

Useful flags:
- `--d-model` (default 128)
- `--num-heads` (default 4)
- `--num-layers` (default 4)
- `--d-ff` (default 512)
- `--lr` (default 3e-4)
- `--dropout` (default 0.1)
- `--grad-accum-steps` accumulate steps to emulate larger batch
- `--no-amp` disable mixed precision (enabled by default on CUDA)
- `--prompt` seed text for generation
- `--max-new-tokens` tokens to generate after training
- `--save-path` checkpoint path (default `models/small_llm.pth`)

The training script saves a checkpoint including model weights, tokenizer mappings, and config at `models/small_llm.pth`.

## Generate

Use a saved checkpoint to generate from a prompt without retraining:

```
python -m small_llm.generate --checkpoint models/small_llm.pth --prompt "The " --max-new-tokens 200
```

Tuning:
- `--temperature` (higher = more random)
- `--top-k` (restrict sampling to top-k tokens)

Or use the unified CLI (supports interactive prompt if `--prompt` is omitted):

```
python -m small_llm generate --checkpoint models/small_llm.pth --max-new-tokens 200
```

## Notes

- Windows-friendly: `num_workers=0` is set in `small_llm/train.py` so DataLoader works without fork.
- GPU is optional. If available, training runs on CUDA automatically.
- This is character-level, so coherence improves with longer training and/or larger model settings.

## GPU Tips

- 4GB VRAM recommended command:
  - `python -m small_llm train --epochs 15 --seq-length 128 --batch-size 8 --grad-accum-steps 4`
- Mixed precision (AMP) is on by default on CUDA, reducing memory and speeding up training.
- Increase `--epochs` rather than `--seq-length` if you run out of memory.

## Files

- `small_llm/train.py`: main training entrypoint
- `small_llm/generate.py`: checkpoint-based text generation
- `requirements.txt`: dependencies
- `.gitignore`: common Python and artifact ignores
