"""LFM3 22-dataset suite (frontier-model reasoning) for YuLan-Mini loop adaptation.

Ported from /root/lfm3-plateau/train/datasets_lfm3.py (schema-tolerant
converters, proven in the LFM3 Plateau + snl-loop-lora runs) with these fixes:

  * the two invalid ``angrygiraffe/`` entries (roleplay/instruct, empty repo id)
    are replaced by ``claude_reasoning`` = angrygiraffe/claude-opus-4.6-4.7-
    reasoning-8.7k (frontier CoT, repo id verified on HF) — same substitution
    the snl-loop-lora run made;
  * ``bigcode/commitpackft`` is script-based and unsupported by current
    ``datasets`` streaming — dropped (as in the snl run);
  * all other repo ids verified with HfApi(repo_type="dataset") on 2026-12-29.

Net: 21 sources covering reasoning (SmartCode-Fable distill CoT, claude
reasoning, CoT math/physics/code, codeforces CoT, supra CoT), agentic/code
(react-code, tool-calling, trajectories, maple, webdev, nextjs, 3dcodeverse),
and general/chat (hermes NoCOT, longwriter, writingprompts, roleplay).

Samples are rendered with the target tokenizer's chat template; the loss mask
covers **every assistant turn** (multi-turn safe), computed by rendering
prefix/suffix boundaries like snl's prepare_data.py. Raw-text sources
(3dcodeverse) get full-token loss.
"""

from __future__ import annotations

import json
import random
from typing import Any, Dict, List, Optional, Tuple

from datasets import load_dataset

# LFM3 suite (22 → 21 valid sources; see module docstring)
DATASETS: List[Dict[str, Any]] = [
    dict(key="smartcode_fable", repo="mfielding92/SmartCode-Fable-5-Distill-CoT-Reasoning-1000x", limit=800),
    dict(key="react_code", repo="cfahlgren1/react-code-instructions", limit=800),
    dict(key="html_css_js_cot", repo="AdhyanshVerma/html-css-js-cot", limit=800),
    dict(key="cot_code_instruction", repo="DONG19/CoT_code_instruction_dataset", limit=600),
    dict(key="cot_math", repo="Open-COT-Data/COT-Dataset-Math", limit=400),
    dict(key="cot_physics", repo="0xZee/dataset-CoT-Physics-2254", limit=300),
    dict(key="agentic_trajectories", repo="thoughtworks/agentic-coding-trajectories", limit=1200),
    dict(key="codeforces_cots", repo="open-r1/codeforces-cots", config="solutions_py_decontaminated", limit=500),
    dict(key="qwen35_toolcalling", repo="Mustafaege/qwen3.5-toolcalling-v1", limit=800),
    dict(key="vulcan", repo="xlelords/vulcan", limit=400),
    dict(key="supra_cot", repo="SupraLabs/Supra-Reasoning-CoT-Dataset-v2", limit=400),
    dict(key="3dcodeverse", repo="3dcodeverse/3dcodeverse-2m", config="default", split="text",
         limit=800, stride=25),
    dict(key="claude_reasoning", repo="angrygiraffe/claude-opus-4.6-4.7-reasoning-8.7k", limit=600),
    dict(key="maple", repo="tudor-iustin22/maple", limit=1000),
    dict(key="webdev", repo="ameeq-ul-haq/WebDev-Dataset", limit=800),
    dict(key="nextjs", repo="Tesslate/Next.js-Dataset", limit=600),
    dict(key="hermes_nocot", repo="LiteMind/hermes-agent-NoCOT", limit=800, reservoir=True),
    dict(key="longwriter", repo="zai-org/LongWriter-6k", limit=800),
    dict(key="writingprompts", repo="euclaise/writingprompts", limit=2000),
    dict(key="combined_roleplay", repo="agentlans/combined-roleplay", config="multiturn_mix_v3_1k", limit=1500),
]

ALL_KEYS = [e["key"] for e in DATASETS]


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


def _norm_messages(msgs: Any) -> Optional[List[Dict[str, str]]]:
    out: List[Dict[str, str]] = []
    if isinstance(msgs, str):
        try:
            msgs = json.loads(msgs)
        except Exception:
            return None
    if not isinstance(msgs, list):
        return None
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = m.get("role") or m.get("from") or "user"
        content = m.get("content")
        if content is None:
            content = m.get("value") or m.get("text") or ""
        if isinstance(content, list):
            parts = []
            for c in content:
                if isinstance(c, dict):
                    parts.append(str(c.get("text") or c.get("content") or ""))
                else:
                    parts.append(str(c))
            content = "".join(parts)
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        role = {"human": "user", "gpt": "assistant", "model": "assistant",
                "assistant": "assistant", "system": "system", "user": "user",
                "tool": "tool"}.get(role, role)
        if content.strip():
            out.append({"role": role, "content": content})
    return out or None


def _qa(question: Any, answer: Any) -> Optional[List[Dict[str, str]]]:
    if question and answer:
        return [
            {"role": "user", "content": str(question)},
            {"role": "assistant", "content": str(answer)},
        ]
    return None


def convert_row(key: str, row: Dict[str, Any]) -> Optional[Any]:
    """Row → chat message list, or raw string for text-only sources."""
    msgs = _first(row, ["messages", "messages_json", "conversations", "conversation", "chat", "trajectory"])
    if msgs is not None:
        nm = _norm_messages(msgs)
        if nm:
            return nm

    if key == "html_css_js_cot":
        q = _first(row, ["question_text", "question_full_response"])
        a = _first(row, ["solution_full_response", "solution_code", "solution_thinking_trace"])
        return _qa(q, a)
    if key in ("cot_code_instruction", "cot_math"):
        ins = _first(row, ["instruction", "question", "problem"])
        inp = _first(row, ["input", "context"])
        out = _first(row, ["output", "response", "answer", "solution"])
        q = f"{ins}\n\n{inp}" if inp else ins
        return _qa(q, out)
    if key == "cot_physics":
        q = _first(row, ["question", "problem"])
        a = _first(row, ["response", "answer", "solution"])
        cot = _first(row, ["CoT", "cot"])
        if cot and a:
            a = f"{cot}\n\n{a}"
        return _qa(q, a)
    if key == "codeforces_cots":
        q = _first(row, ["problem", "query", "prompt", "question", "title"])
        a = _first(row, ["solution", "response", "answer", "output", "completion"])
        return _qa(q, a)
    if key == "3dcodeverse":
        txt = _first(row, ["text", "content", "prompt", "code"])
        return str(txt) if txt else None
    if key == "webdev":
        ins = _first(row, ["instruction", "prompt", "question", "task"])
        inp = _first(row, ["input", "context"])
        q = f"{ins}\n\n{inp}" if inp else ins
        return _qa(q, _first(row, ["output", "response", "answer", "completion"]))
    if key == "nextjs":
        q = _first(row, ["question", "instruction", "prompt", "task"])
        a = _first(row, ["response", "output", "answer", "completion"])
        reasoning = _first(row, ["reasoning", "CoT"])
        if reasoning and a:
            a = f"{reasoning}\n\n{a}"
        return _qa(q, a)
    if key == "maple":
        return _qa(_first(row, ["instruction", "question", "prompt", "problem", "input"]),
                   _first(row, ["output", "response", "answer", "solution", "completion"]))
    if key == "supra_cot":
        q = _first(row, ["user", "instruction", "question", "prompt", "problem"])
        cot = _first(row, ["CoT", "cot", "thinking"])
        a = _first(row, ["assistant", "output", "response", "answer", "solution"])
        if cot and a:
            a = f"{cot}\n\n{a}"
        return _qa(q, a)
    if key == "vulcan":
        return _qa(_first(row, ["instruction", "question", "prompt"]),
                   _first(row, ["output", "response", "answer", "completion"]))
    if key == "agentic_trajectories":
        return _qa(_first(row, ["instruction", "question", "prompt", "task"]),
                   _first(row, ["output", "response", "answer", "solution", "trajectory"]))
    if key == "writingprompts":
        return _qa(_first(row, ["prompt", "question"]), _first(row, ["story", "response", "output"]))
    if key == "claude_reasoning":
        return _qa(_first(row, ["instruction", "question", "prompt", "problem"]),
                   _first(row, ["output", "response", "answer", "solution", "completion", "reasoning"]))

    # generic fallbacks
    q = _first(row, ["instruction", "question", "prompt", "problem", "input", "query", "text"])
    a = _first(row, ["output", "response", "answer", "solution", "completion", "messages"])
    if q is not None and a is not None and isinstance(q, str) and isinstance(a, str):
        return _qa(q, a)
    txt = _first(row, ["text", "content", "code"])
    if isinstance(txt, str) and txt.strip():
        return txt
    return None


def entry_dataset(entry: Dict[str, Any], streaming: bool = True):
    kw: Dict[str, Any] = {}
    if entry.get("config"):
        kw["name"] = entry["config"]
    if entry.get("data_files"):
        kw["data_files"] = entry["data_files"]
    return load_dataset(entry["repo"], split=entry.get("split", "train"),
                        streaming=streaming, **kw)


# Pathological rows (whole-repo text dumps in sources like 3dcodeverse) would
# blow the shuffle buffer / tokenizer memory; anything past this would be
# dropped by max_len anyway, so skip it early.
MAX_ROW_CHARS = 100_000


def _row_ok(out: Any) -> bool:
    if isinstance(out, str):
        return len(out) <= MAX_ROW_CHARS
    if isinstance(out, list):
        return sum(len(str(m.get("content", ""))) for m in out) <= MAX_ROW_CHARS
    return out is not None


def iter_rows(entry: Dict[str, Any], max_rows: int, seed: int = 0,
              streaming: bool = True, buffer_size: Optional[int] = None):
    """Yield converted samples for one source, stopping at ``max_rows``.

    Failed conversions and oversized rows are skipped without consuming the
    row budget. Reservoir shuffle buffer defaults to 500 rows — 2000-row
    buffers on huge-text sources (3dcodeverse) OOM'd a 4 GB cgroup.
    """
    ds = entry_dataset(entry, streaming=streaming)
    if streaming and entry.get("reservoir"):
        try:
            ds = ds.shuffle(seed=seed, buffer_size=buffer_size or 500)
        except Exception:
            pass
    # stride sampling: memory-safe alternative to shuffle-buffering for sources
    # whose parquet prefetch explodes (3dcodeverse shuffle spiked RSS 340MB→6.3GB
    # on row 0 in a 4GB cgroup — killed the sweep three times).
    stride = entry.get("stride")
    got = 0
    for i, row in enumerate(ds):
        if stride and i % stride:
            continue
        out = convert_row(entry["key"], row)
        if out is None or not _row_ok(out):
            continue
        yield out
        got += 1
        if got >= max_rows:
            break


def _assistant_spans(tokenizer, msgs: List[Dict[str, str]]) -> Tuple[List[int], List[int]]:
    """Render chat template; return (ids, [(start, end), ...]) covering every
    assistant turn. Spans are computed by rendering prefix/suffix boundaries so
    they match the real template exactly (snl prepare_data.py approach)."""
    full = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    spans = []
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        prefix = tokenizer.apply_chat_template(msgs[:i], tokenize=False, add_generation_prompt=True)
        start = len(tokenizer(prefix, add_special_tokens=False)["input_ids"])
        upto = tokenizer.apply_chat_template(msgs[: i + 1], tokenize=False, add_generation_prompt=False)
        end = len(tokenizer(upto, add_special_tokens=False)["input_ids"])
        if end > start:
            spans.append((start, end))
    return ids, spans


def build_lfm3_samples(
    tokenizer,
    keys: Optional[List[str]] = None,
    rows_per_source: int = 400,
    max_len: int = 4096,
    seed: int = 42,
    verbose: bool = True,
) -> List[Tuple[List[int], List[int]]]:
    """Build (input_ids, loss_mask) samples from the LFM3 suite.

    Chat samples: loss on assistant turns only. Raw-text samples: full loss.
    Samples longer than ``max_len`` are dropped (never truncated), counted.
    """
    entries = [e for e in DATASETS if not keys or e["key"] in keys]
    unknown = [k for k in (keys or []) if k not in ALL_KEYS]
    if unknown:
        raise ValueError(f"unknown lfm3 keys: {unknown}; have {ALL_KEYS}")

    samples: List[Tuple[List[int], List[int]]] = []
    for e in entries:
        key = e["key"]
        got = dropped = 0
        for out in iter_rows(e, rows_per_source, seed=seed):
            if isinstance(out, str):  # raw text → full loss
                ids = tokenizer(out, add_special_tokens=False)["input_ids"]
                if len(ids) > max_len:
                    dropped += 1
                    continue
                samples.append((ids, [1] * len(ids)))
            else:
                ids, spans = _assistant_spans(tokenizer, out)
                if len(ids) > max_len or not spans:
                    dropped += 1
                    continue
                mask = [0] * len(ids)
                for s, t in spans:
                    for j in range(s, min(t, len(ids))):
                        mask[j] = 1
                samples.append((ids, mask))
            got += 1
        if verbose:
            print(f"[lfm3_data] {key:22s} +{got:5d} samples (dropped {dropped} > {max_len} tok)",
                  flush=True)
    if verbose:
        tot = sum(sum(m) for _, m in samples)
        print(f"[lfm3_data] total {len(samples)} samples, {tot} loss tokens", flush=True)
    return samples