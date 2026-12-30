#!/usr/bin/env python3
"""consolidate_memory.py — Learner-1-style memory consolidation pass.

Instead of baking a dataset into weights (slow LoRA training), run the model
as a "learner" over dataset chunks at inference speed and write distilled
memory entries that can be retrieved into context at inference time.

Input: pre-tokenized chunk jsonl ({"ids": [...], "src": ..., "cat": ...})
       — detokenized to text per chunk.
Output: one record per chunk:
  {"src": ..., "cat": ..., "head": first-120-chars, "response": raw learner output}

Usage (GPU box):
  python scripts/consolidate_memory.py --in data-mix/corpus-deepweb-train.jsonl \
      --out memories-deepweb-pilot.jsonl --limit 100
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformers import AutoTokenizer
from yulan_loop import LoopedLlama


def _norm_entry(e):
    """Unwrap a single memory entry to a plain string (handles {'string': x} etc.)."""
    if isinstance(e, str):
        return e.strip()
    if isinstance(e, dict):
        for k in ("string", "text", "memory", "entry", "content", "value", "fact"):
            v = e.get(k)
            if isinstance(v, str):
                return v.strip()
        for v in e.values():
            if isinstance(v, str):
                return v.strip()
    return str(e).strip()


def extract_entries(resp):
    """Robustly extract <=5 memory-entry strings from a raw writer response.

    Handles the shapes a 2.4B writer actually emits: fenced JSON, bare JSON
    array, numbered lists of quoted strings (often after a preamble like
    'Here are five short strings...'), and dict-shaped entries
    ({'string': x} -> x). Returns None if nothing extractable is found.
    """
    if not resp:
        return None
    m = re.search(r"```(?:json)?\s*(\[[\s\S]*?\])\s*```", resp)
    if m:
        try:
            arr = json.loads(m.group(1))
            if isinstance(arr, list):
                return [_norm_entry(e) for e in arr][:5]
        except Exception:
            pass
    m = re.search(r"\[[\s\S]*\]", resp)
    if m:
        try:
            arr = json.loads(m.group(0))
            if isinstance(arr, list):
                return [_norm_entry(e) for e in arr][:5]
        except Exception:
            pass
    items = re.findall(r'(?:^|\n)\s*\d+[.)]\s*"([^"]{3,})"', resp)
    if items:
        return [s.strip() for s in items][:5]
    items = re.findall(r'(?:^|\n)\s*\d+[.)]\s*([^\n]{3,})', resp)
    if items:
        return [s.strip().strip('"') for s in items][:5]
    return None


LEARNER_INSTR = (
    "You are a memory consolidation model. From the TEXT below, write memory entries "
    "that would be useful to remember for later sessions: key facts, domain knowledge, "
    "recurring patterns, notable style or language features. "
    "Output ONLY a JSON list of at most 5 short strings (each max 15 words). "
    "Never repeat example-like generic content — extract only from the TEXT. "
    "If the text contains nothing worth remembering, output [].\n\nTEXT:\n"
)

VERIFY_INSTR = (
    "You are a strict fact-checker. SOURCE TEXT:\n{text}\n\n"
    "Check each CLAIM below against the source text. For each, output exactly one "
    "line: 'N: SUPPORTED', 'N: UNSUPPORTED', or 'N: CORRECTED: <fixed claim>'.\n\n"
    "CLAIMS:\n{claims}\n"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="yulan-team/YuLan-Mini-Instruct")
    ap.add_argument("--loops", type=int, default=1,
                    help="1 = plain base (fastest); 2 = looped x2 (slower, adapted)")
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--max-chunk-tokens", type=int, default=3000)
    ap.add_argument("--max-new", type=int, default=448)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    print(f"device={dev} dtype={dtype} loops={args.loops}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.base)

    if args.loops > 1:
        m = LoopedLlama.from_pretrained(args.base, num_loops=args.loops, loop_start=28,
                                        loop_end=56, gate_mode="gated", torch_dtype=dtype)
    else:
        m = LoopedLlama.from_pretrained(args.base, num_loops=1, gate_mode="residual",
                                        torch_dtype=dtype)
    m = m.to(dev).eval()

    out_f = open(args.out, "w")
    n_done = n_skipped = 0
    t0 = time.time()
    with open(args.inp) as f:
        for i, line in enumerate(f):
            if i < args.start:
                continue
            if n_done >= args.limit:
                break
            o = json.loads(line)
            ids = o["ids"][:args.max_chunk_tokens]
            text = tok.decode(ids, skip_special_tokens=True)
            if len(text) < 200:
                n_skipped += 1
                continue
            msgs = [{"role": "user", "content": LEARNER_INSTR + text}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            pids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
            with torch.no_grad():
                out_ids = m.generate(pids, max_new_tokens=args.max_new, do_sample=False)
            resp = tok.decode(out_ids[0, pids.shape[1]:], skip_special_tokens=True).strip()
            entries = extract_entries(resp)
            rec = {"src": o.get("src", "?"), "cat": o.get("cat", "?"),
                   "head": text[:120].replace("\n", " "), "response": resp,
                   "entries": entries,
                   "parse_ok": isinstance(entries, list) and len(entries) > 0}
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()
            n_done += 1
            if n_done % 10 == 0:
                el = time.time() - t0
                print(f"{n_done} chunks ({el:.0f}s, {el / n_done:.1f}s/chunk, "
                      f"~{args.max_chunk_tokens / (el / n_done):.0f} tok/s prefill-rate)", flush=True)
    out_f.close()
    print(f"done: {n_done} chunks (skipped {n_skipped}) → {args.out} "
          f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()