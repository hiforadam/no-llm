# Minimal Nonlinear Collision Engine (v2) — With Text Generation

**⚠️ License: Non-Commercial Use Only**  
This software is licensed under a non-commercial license. Commercial use is prohibited. See [LICENSE](LICENSE) for details.

This is the minimal implementation of the system you described, **with text generation**:

- No tokenization
- No embeddings
- No attention / transformers
- No trainable weights
- Data is the "rules": generation only uses next-character candidates observed in the corpus
- The frozen model is a snapshot of:
  - collision state (non-linear structural updates)
  - corpus-derived candidate index (context -> set of next chars, **no counts**)

## Files

- `engine.py` — collision dynamics + corpus-derived rule index + generation
- `main.py` — CLI: convert / train / inspect / generate
- `data/corpus.jsonl` — your original file (reference)
- `data/corpus.txt` — converted TXT corpus

## Usage

### Train + Freeze
```bash
python main.py train --data data/corpus.txt --out artifacts/model.pkl --log_every 200
```

Quick test:
```bash
python main.py train --data data/corpus.txt --out artifacts/model.pkl --max_lines 300 --log_every 100
```

### Inspect
```bash
python main.py inspect --model artifacts/model.pkl
```

### Generate text
```bash
python main.py generate --model artifacts/model.pkl --prompt "Large language models " --max_new_chars 300
```

If you want generation to modify the frozen state (still no weights), add:
```bash
python main.py generate --model artifacts/model.pkl --prompt "Large language models " --max_new_chars 300 --write_back
```

## How generation respects "data is rules"
During training we build a rule index from the corpus:
- For each context tail (last N bytes), we store the **set** of next characters that appeared after that context anywhere in the corpus.
- At generation time we only choose among those next-char candidates.
Selection is done by collision scoring (non-linear structural change), not by probability weights.
