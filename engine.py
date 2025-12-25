"""
Nonlinear Collision Engine (minimal + text generation)

Constraints honored:
- No tokenization / embeddings / attention / transformers.
- No trainable weights.
- Data is the "rules": generation only uses next-character candidates observed in the corpus.
- The frozen model stores:
  (1) collision state snapshot
  (2) a data-derived *candidate index* (context-hash -> set of next chars)

Note:
- We store candidates as sets (no counts/frequencies).
- Selection is driven by collision dynamics (non-linear structural change), not probability weights.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Iterable, Optional, Set, Tuple
import hashlib


def _u64_from_bytes(b: bytes) -> int:
    h = hashlib.blake2b(b, digest_size=8).digest()
    return int.from_bytes(h, "little", signed=False)


def atoms_from_text(text: str, *, window: int = 9, stride: int = 5, max_atoms: int = 128) -> List[int]:
    """
    Deterministic integer atoms from raw text bytes.
    Not a tokenizer or embedding: no vocab, no training, no learned parameters.
    """
    b = text.encode("utf-8", errors="replace")
    n = len(b)
    atoms: List[int] = []

    atoms.append(_u64_from_bytes(b))  # whole-string atom

    if n < window:
        return atoms

    for i in range(0, n - window + 1, stride):
        atoms.append(_u64_from_bytes(b[i:i + window]))
        if len(atoms) >= max_atoms:
            break

    return atoms


@dataclass
class CollisionEvent:
    kind: str         # "emerge" | "collapse" | "flip"
    atom: int
    phase_in: int
    phase_out: int


@dataclass
class FrozenState:
    """
    Discrete non-linear structural state.

    structure:
        atom -> phase in {-1, +1}
    memory:
        atom -> tension count (integers only; not learned weights)
    """
    structure: Dict[int, int] = field(default_factory=dict)
    memory: Dict[int, int] = field(default_factory=dict)
    steps: int = 0
    recent: List[List[CollisionEvent]] = field(default_factory=list)

    def snapshot_stats(self) -> Dict[str, int]:
        return {
            "steps": self.steps,
            "active_atoms": len(self.structure),
            "memory_atoms": len(self.memory),
            "recent_traces": len(self.recent),
        }


@dataclass
class FrozenModel:
    """
    Frozen artifact:
      - state: collision state snapshot
      - index: corpus-derived context -> candidate next chars (no counts)
      - params: small deterministic knobs for reproducibility
    """
    state: FrozenState
    index: Dict[int, Set[str]] = field(default_factory=dict)
    global_candidates: Set[str] = field(default_factory=set)
    ctx_bytes: int = 24  # context size for indexing (bytes)
    max_candidates: int = 96  # cap candidate sets to keep minimal


def _incoming_phase(atom: int, t: int) -> int:
    return +1 if ((atom ^ (t * 0x9E3779B97F4A7C15)) & 1) == 0 else -1


def collide(state: FrozenState, atoms: Iterable[int], *, t: Optional[int] = None, trace_limit: int = 12) -> List[CollisionEvent]:
    if t is None:
        t = state.steps + 1

    events: List[CollisionEvent] = []
    for a in atoms:
        pin = _incoming_phase(a, t)
        pout = state.structure.get(a, 0)

        if pout == 0:
            state.structure[a] = pin
            events.append(CollisionEvent("emerge", a, pin, pin))
            state.memory[a] = state.memory.get(a, 0) + 1
        else:
            if pout == pin:
                del state.structure[a]
                events.append(CollisionEvent("collapse", a, pin, 0))
                state.memory[a] = state.memory.get(a, 0) + 2
            else:
                state.structure[a] = pin
                events.append(CollisionEvent("flip", a, pin, pin))
                state.memory[a] = state.memory.get(a, 0) + 3

    if events:
        state.recent.append(events[:trace_limit])
        if len(state.recent) > 32:
            state.recent = state.recent[-32:]

    state.steps += 1
    return events


def simulate_score(state: FrozenState, atoms: List[int], *, action: str) -> int:
    if action == "skip":
        return 0

    tmp = FrozenState(structure=dict(state.structure), memory=dict(state.memory), steps=state.steps)

    if action == "direct":
        ev = collide(tmp, atoms, t=tmp.steps + 1)
    elif action == "negate":
        ev = collide(tmp, atoms, t=tmp.steps + 2)
    else:
        raise ValueError(f"unknown action: {action}")

    score = 0
    for e in ev:
        if e.kind == "emerge":
            score += 1
        elif e.kind == "collapse":
            score += 3
        elif e.kind == "flip":
            score += 2

    score += min(len(tmp.structure), 256) // 16
    return score


def choose_action(state: FrozenState, atoms: List[int]) -> str:
    actions = ["direct", "negate", "skip"]
    scored = [(simulate_score(state, atoms, action=a), a) for a in actions]
    scored.sort(reverse=True)
    return scored[0][1]


# -------------------------
# Corpus-derived "rules" index
# -------------------------

def _ctx_key_from_text(text: str, ctx_bytes: int) -> int:
    b = text.encode("utf-8", errors="replace")
    tail = b[-ctx_bytes:] if len(b) > ctx_bytes else b
    return _u64_from_bytes(tail)


def build_candidate_index(
    corpus_lines: Iterable[str],
    *,
    ctx_bytes: int = 24,
    max_candidates: int = 96
) -> Tuple[Dict[int, Set[str]], Set[str]]:
    """
    Builds an index of next-character candidates strictly derived from the corpus.

    We store:
      key(context_tail_bytes) -> set({next_char})
    and a global candidate set (all chars seen).

    No probabilities, no counts, no weights.
    """
    index: Dict[int, Set[str]] = {}
    global_candidates: Set[str] = set()

    for line in corpus_lines:
        if not line:
            continue

        # Build transitions over raw characters (not tokens)
        # Context is derived from the *already produced* prefix.
        prefix = ""
        for ch in line:
            key = _ctx_key_from_text(prefix, ctx_bytes)
            s = index.get(key)
            if s is None:
                s = set()
                index[key] = s
            if len(s) < max_candidates:
                s.add(ch)
            global_candidates.add(ch)
            prefix += ch

        # Also allow newline transitions
        key = _ctx_key_from_text(line, ctx_bytes)
        s = index.get(key)
        if s is None:
            s = set()
            index[key] = s
        if len(s) < max_candidates:
            s.add("\n")
        global_candidates.add("\n")

    return index, global_candidates


# -------------------------
# Text generation using collisions (no weights)
# -------------------------

def select_next_char(model: FrozenModel, text_so_far: str, *, window: int = 9, stride: int = 5, max_atoms: int = 128) -> str:
    """
    Choose next character from corpus-derived candidates, using collision scoring.
    """
    key = _ctx_key_from_text(text_so_far, model.ctx_bytes)
    candidates = model.index.get(key)
    if not candidates:
        candidates = model.global_candidates or set(" \n")

    # Evaluate each candidate via collision score on (text_so_far + candidate)
    best = None
    best_score = None

    # Deterministic tie-breaker via hash
    def tie_key(ch: str) -> int:
        return _u64_from_bytes((text_so_far + ch).encode("utf-8", errors="replace"))

    for ch in candidates:
        atoms = atoms_from_text(text_so_far + ch, window=window, stride=stride, max_atoms=max_atoms)
        # Use "direct" scoring for generation step (minimal)
        score = simulate_score(model.state, atoms, action="direct")
        if best is None or score > best_score or (score == best_score and tie_key(ch) < tie_key(best)):
            best = ch
            best_score = score

    return best if best is not None else " "


def generate_text(
    model: FrozenModel,
    prompt: str,
    *,
    max_new_chars: int = 240,
    window: int = 9,
    stride: int = 5,
    max_atoms: int = 128,
    write_back: bool = False
) -> str:
    """
    Generate text character-by-character:
    - Candidates come strictly from the corpus-derived index.
    - Choice is driven by collision dynamics.
    - If write_back=True, the collision state is updated (still no weights).
    """
    text = prompt
    tmp_state = model.state if write_back else FrozenState(structure=dict(model.state.structure), memory=dict(model.state.memory), steps=model.state.steps)

    # Use the chosen state object
    state_ref = tmp_state

    for _ in range(max_new_chars):
        # Temporarily swap the model state pointer for scoring/collisions
        original_state = model.state
        model.state = state_ref

        ch = select_next_char(model, text, window=window, stride=stride, max_atoms=max_atoms)
        text += ch

        # Collide on the new text suffix atomically (data-driven, non-linear)
        atoms = atoms_from_text(text, window=window, stride=stride, max_atoms=max_atoms)
        collide(state_ref, atoms, t=state_ref.steps + 1)

        # Restore pointer
        model.state = original_state

    # If we wrote back, update the model's state
    if write_back:
        model.state = state_ref

    return text
