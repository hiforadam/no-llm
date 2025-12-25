#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

from engine import (
    FrozenState, FrozenModel,
    atoms_from_text, choose_action, collide,
    build_candidate_index, generate_text
)


def cmd_convert(args: argparse.Namespace) -> int:
    src = Path(args.src)
    dst = Path(args.dst)
    dst.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    with src.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    for k in ["text", "content", "prompt", "completion", "instruction", "message"]:
                        v = obj.get(k)
                        if isinstance(v, str) and v.strip():
                            lines.append(v.strip())
                            break
                    else:
                        parts = [v.strip() for v in obj.values() if isinstance(v, str) and v.strip()]
                        lines.append(" ".join(parts) if parts else json.dumps(obj, ensure_ascii=False))
                else:
                    lines.append(str(obj))
            except Exception:
                lines.append(raw)

    def norm(s: str) -> str:
        return " ".join(s.replace("\r", "\n").split())

    out = []
    seen = set()
    for s in lines:
        s = norm(s)
        if s and s not in seen:
            seen.add(s)
            out.append(s)

    dst.write_text("\n".join(out) + ("\n" if out else ""), encoding="utf-8")
    print(f"Wrote {len(out)} lines to {dst}")
    return 0


def load_lines(path: Path, max_lines: int | None = None):
    n = 0
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.rstrip("\n")
            if not s.strip():
                continue
            yield s
            n += 1
            if max_lines is not None and n >= max_lines:
                break


def cmd_train(args: argparse.Namespace) -> int:
    data_path = Path(args.data)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1) Collision scan (no weights)
    state = FrozenState()

    lines_cache = []
    for i, text in enumerate(load_lines(data_path, args.max_lines), start=1):
        lines_cache.append(text)
        atoms = atoms_from_text(text, window=args.window, stride=args.stride, max_atoms=args.max_atoms)
        action = choose_action(state, atoms)

        if action == "skip":
            state.steps += 1
        elif action == "direct":
            collide(state, atoms, t=state.steps + 1)
        elif action == "negate":
            collide(state, atoms, t=state.steps + 2)

        if args.log_every and (i % args.log_every == 0):
            st = state.snapshot_stats()
            print(f"[{i}] steps={st['steps']} active_atoms={st['active_atoms']} memory_atoms={st['memory_atoms']}")

    # 2) Build corpus-derived candidate index (rules for generation)
    index, global_candidates = build_candidate_index(
        lines_cache,
        ctx_bytes=args.ctx_bytes,
        max_candidates=args.max_candidates
    )

    model = FrozenModel(
        state=state,
        index=index,
        global_candidates=global_candidates,
        ctx_bytes=args.ctx_bytes,
        max_candidates=args.max_candidates
    )

    with out_path.open("wb") as f:
        pickle.dump(model, f)

    st = model.state.snapshot_stats()
    print(f"Saved frozen model to {out_path}")
    print(f"Final: steps={st['steps']} active_atoms={st['active_atoms']} memory_atoms={st['memory_atoms']}")
    print(f"Index keys: {len(model.index)} | Global candidates: {len(model.global_candidates)}")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    model_path = Path(args.model)
    with model_path.open("rb") as f:
        model: FrozenModel = pickle.load(f)

    st = model.state.snapshot_stats()
    print("=== FrozenModel stats ===")
    for k, v in st.items():
        print(f"{k}: {v}")

    print(f"index_keys: {len(model.index)}")
    print(f"global_candidates: {len(model.global_candidates)}")
    print(f"ctx_bytes: {model.ctx_bytes}")
    print(f"max_candidates: {model.max_candidates}")

    # Show a few memory hotspots
    hotspots = sorted(model.state.memory.items(), key=lambda kv: kv[1], reverse=True)[:10]
    print("\n=== Memory hotspots (atom -> tension_count) ===")
    for a, c in hotspots:
        print(a, "->", c)

    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    model_path = Path(args.model)
    with model_path.open("rb") as f:
        model: FrozenModel = pickle.load(f)

    out = generate_text(
        model,
        args.prompt,
        max_new_chars=args.max_new_chars,
        window=args.window,
        stride=args.stride,
        max_atoms=args.max_atoms,
        write_back=args.write_back
    )

    print(out)

    if args.write_back:
        with model_path.open("wb") as f:
            pickle.dump(model, f)

    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Minimal Nonlinear Collision Engine + Generation (no tokenization/embeddings/attention/weights)."
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("convert", help="Convert JSONL corpus to plain TXT.")
    c.add_argument("--src", required=True, help="Path to corpus.jsonl")
    c.add_argument("--dst", required=True, help="Path to corpus.txt")
    c.set_defaults(func=cmd_convert)

    t = sub.add_parser("train", help="Train (collision-scan) + freeze rules-index into a model file.")
    t.add_argument("--data", required=True, help="Path to corpus.txt")
    t.add_argument("--out", default="artifacts/model.pkl", help="Output model path")
    t.add_argument("--max_lines", type=int, default=None, help="Limit number of lines for quick tests")
    t.add_argument("--log_every", type=int, default=200, help="Log every N lines (0 to disable)")
    t.add_argument("--window", type=int, default=9)
    t.add_argument("--stride", type=int, default=5)
    t.add_argument("--max_atoms", type=int, default=128)
    t.add_argument("--ctx_bytes", type=int, default=24, help="Context tail size (bytes) for corpus rule index")
    t.add_argument("--max_candidates", type=int, default=96, help="Max next-char candidates per context key")
    t.set_defaults(func=cmd_train)

    i = sub.add_parser("inspect", help="Inspect a frozen model.")
    i.add_argument("--model", default="artifacts/model.pkl", help="Model path")
    i.set_defaults(func=cmd_inspect)

    g = sub.add_parser("generate", help="Generate text using corpus rules + collision dynamics.")
    g.add_argument("--model", default="artifacts/model.pkl", help="Model path")
    g.add_argument("--prompt", required=True, help="Prompt prefix")
    g.add_argument("--max_new_chars", type=int, default=240)
    g.add_argument("--window", type=int, default=9)
    g.add_argument("--stride", type=int, default=5)
    g.add_argument("--max_atoms", type=int, default=128)
    g.add_argument("--write_back", action="store_true", help="If set, update the frozen state during generation.")
    g.set_defaults(func=cmd_generate)

    return p


def main() -> int:
    p = build_parser()
    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
