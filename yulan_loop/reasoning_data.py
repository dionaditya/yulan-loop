"""Reasoning (CoT) dataset registry + converters for looped-adapter training.

Schema-tolerant loaders in the style of the snl-loop-lora registry, narrowed to
reasoning sources. YuLan-Mini-Instruct uses a plain Llama-3 chat template (no
``<think>`` splitting), so chain-of-thought stays as ordinary assistant content:
step-by-step solution followed by the final answer.

Each source yields chat samples ``[{"role": "user", ...}, {"role": "assistant", ...}]``;
the trainer masks the loss to assistant tokens only (``--assistant-only``).

Usage
-----
    from yulan_loop.reasoning_data import build_reasoning_samples
    samples = build_reasoning_samples(
        tokenizer, sources="gsm8k,cot_math:2000", rows_per_source=4000)
    # -> list of (input_ids: list[int], loss_mask: list[int])
"""

from __future__ import annotations

import json
import random
from typing import Any, Dict, List, Optional, Tuple

# key -> (repo, config or None, split, default row cap)
REASONING_SOURCES: Dict[str, Dict[str, Any]] = {
    "gsm8k": dict(repo="openai/gsm8k", config="main", split="train", limit=7473),
    "cot_math": dict(repo="Open-COT-Data/COT-Dataset-Math", config=None, split="train", limit=7500),
    "cot_physics": dict(repo="0xZee/dataset-CoT-Physics-2254", config=None, split="train", limit=2254),
    "codeforces_cots": dict(repo="open-r1/codeforces-cots", config="solutions_py_decontaminated",
                            split="train", limit=20000),
    "supra_cot": dict(repo="SupraLabs/Supra-Reasoning-CoT-Dataset-v2", config=None, split="train",
                      limit=2785),
}

DEFAULT_MIX = ["gsm8k", "cot_math", "codeforces_cots"]


def _first(row: Dict[str, Any], keys: List[str]) -> Any:
    for k in keys:
        if k in row:
            v = row[k]
            if v is None:
                continue
            if isinstance(v, str) and not v.strip():
                continue
            if isinstance(v, (list, dict)) and len(v) == 0:
                continue
            return v
    return None


def _qa(question: Any, answer: Any) -> Optional[List[Dict[str, str]]]:
    if question and answer:
        return [
            {"role": "user", "content": str(question).strip()},
            {"role": "assistant", "content": str(answer).strip()},
        ]
    return None


def convert_row(key: str, row: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    """Row -> chat messages (user question, assistant CoT solution)."""
    # message-style rows first
    msgs = _first(row, ["messages", "conversations", "conversation", "chat"])
    if msgs is not None:
        if isinstance(msgs, str):
            try:
                msgs = json.loads(msgs)
            except Exception:
                msgs = None
        if isinstance(msgs, list):
            norm = []
            for m in msgs:
                if isinstance(m, dict):
                    role = m.get("role") or m.get("from") or "user"
                    content = m.get("content") or m.get("value") or m.get("text") or ""
                    role = {"human": "user", "gpt": "assistant", "model": "assistant"}.get(role, role)
                    if str(content).strip():
                        norm.append({"role": role, "content": str(content)})
            if norm:
                return norm

    if key == "gsm8k":
        # "answer" already contains step-by-step work ending in "#### <num>"
        return _qa(_first(row, ["question"]), _first(row, ["answer"]))
    if key in ("cot_math",):
        ins = _first(row, ["instruction", "question", "problem", "prompt"])
        inp = _first(row, ["input", "context"])
        out = _first(row, ["output", "response", "answer", "solution", "completion"])
        q = f"{ins}\n\n{inp}" if inp else ins
        return _qa(q, out)
    if key == "cot_physics":
        q = _first(row, ["question", "problem"])
        a = _first(row, ["response", "answer", "solution"])
        cot = _first(row, ["CoT", "cot", "reasoning"])
        if cot and a and "####" not in str(a):
            a = f"{str(cot).strip()}\n\nFinal answer: {str(a).strip()}"
        return _qa(q, a)
    if key == "codeforces_cots":
        q = _first(row, ["prompt", "problem", "query", "question", "title"])
        a = _first(row, ["generation", "solution", "response", "answer", "output"])
        return _qa(q, a)
    if key == "supra_cot":
        q = _first(row, ["user", "instruction", "question", "prompt", "problem"])
        cot = _first(row, ["CoT", "cot", "thinking", "reasoning"])
        a = _first(row, ["assistant", "output", "response", "answer", "solution"])
        if cot and a:
            a = f"{str(cot).strip()}\n\nFinal answer: {str(a).strip()}"
        return _qa(q, a)

    # generic fallback
    q = _first(row, ["instruction", "question", "prompt", "problem", "input", "query"])
    a = _first(row, ["output", "response", "answer", "solution", "completion"])
    return _qa(q, a)


def _reservoir(rows: List[Any], k: int, seed: int = 42) -> List[Any]:
    if len(rows) <= k:
        return rows
    rng = random.Random(seed)
    out = rows[:k]
    for i, item in enumerate(rows[k:], start=k):
        j = rng.randint(0, i)
        if j < k:
            out[j] = item
    return out


def load_source(key: str, limit: Optional[int] = None, seed: int = 42):
    """Load one source from HF (datasets lib) and convert to chat samples."""
    from datasets import load_dataset

    spec = REASONING_SOURCES[key]
    ds = load_dataset(spec["repo"], spec["config"], split=spec["split"], streaming=False)
    if limit is None:
        limit = spec["limit"]
    if len(ds) > limit:
        # deterministic downsample (reservoir for big sources keeps it uniform)
        idx = _reservoir(list(range(len(ds))), limit, seed)
        ds = ds.select(idx)
    out = []
    for row in ds:
        msgs = convert_row(key, dict(row))
        if msgs:
            out.append(msgs)
    return out


def build_reasoning_samples(
    tokenizer,
    sources: str = "reasoning",
    rows_per_source: Optional[int] = None,
    seed: int = 42,
    max_len: int = 4096,
) -> List[Tuple[List[int], List[int]]]:
    """Build (input_ids, loss_mask) samples; loss on assistant turns only.

    ``sources``: "reasoning" (default mix), a comma list of source keys, or
    per-source caps like "gsm8k,cot_math:2000".
    """
    if sources in ("reasoning", "default", ""):
        parts = list(DEFAULT_MIX)
    else:
        parts = [p.strip() for p in sources.split(",") if p.strip()]
    norm = []
    for part in parts:
        if ":" in part:
            k, cap = part.split(":", 1)
            norm.append((k.strip(), int(cap)))
        else:
            norm.append((part, rows_per_source))

    samples: List[Tuple[List[int], List[int]]] = []
    for key, cap in norm:
        if key not in REASONING_SOURCES:
            raise ValueError(f"unknown reasoning source {key!r}; have {sorted(REASONING_SOURCES)}")
        rows = load_source(key, limit=cap, seed=seed)
        n_before = len(samples)
        for msgs in rows:
            prompt_msgs = msgs[:-1]
            prompt = tokenizer.apply_chat_template(prompt_msgs, tokenize=False,
                                                   add_generation_prompt=True)
            full = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            f_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
            if len(f_ids) - len(p_ids) < 1 or len(f_ids) > max_len:
                continue
            mask = [0] * len(p_ids) + [1] * (len(f_ids) - len(p_ids))
            samples.append((f_ids[:max_len], mask[:max_len]))
        print(f"[reasoning_data] {key}: {len(samples) - n_before} samples "
              f"(source cap {cap})", flush=True)
    return samples