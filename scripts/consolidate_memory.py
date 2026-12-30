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

LEARNER_INSTR = (
    "You are a memory consolidation model. From the TEXT below, write memory entries "
    "that would be useful to remember for later sessions: key facts, domain knowledge, "
    "recurring patterns, notable style or language features. "
    "Output ONLY a JSON list of at most 5 short strings (each max 15 words). "
    "If the text contains nothing worth remembering, output [].\n\n"
    "EXAMPLES\n"
    "TEXT: Ana walked to the harbor because Don Quijote's ships had finally arrived; "
    "she had not slept in two days and kept checking the manifest for the missing crate.\n"
    "OUTPUT: [\"Ana waits for Don Quijote's ships at the harbor\", "
    "\"Ana has not slept in two days\", \"A manifest crate is missing\"]\n\n"
    "TEXT: The transformer block applies layer norm before attention; residual "
    "connections carry the input forward; position information is injected via "
    "rotary embeddings.\n"
    "OUTPUT: [\"Pre-norm blocks normalize before attention\", "
    "\"Residuals carry the block input forward\", \"RoPE injects position info\"]\n\n"
    "TEXT:\n"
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
            entries = None
            fm = re.search(r"```(?:json)?\s*(\[[\s\S]*?\])\s*```", resp)
            if fm:
                try:
                    entries = json.loads(fm.group(1))
                except Exception:
                    pass
            if entries is None:
                gm = re.search(r"\[[\s\S]*\]", resp)
                if gm:
                    try:
                        entries = json.loads(gm.group(0))
                    except Exception:
                        pass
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