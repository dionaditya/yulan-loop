#!/usr/bin/env python3
"""verify_memories.py — Learner-1-style verifier pass.

Checks each memory entry against its source chunk (SUPPORTED / UNSUPPORTED /
CORRECTED), per record in one batched prompt (one prefill, N verdict lines).
Self-verification variant — Learner-1 uses a separate judge model; ours reuses
the same base (cheaper, weaker — note the limitation in reports).

Source text resolution:
  1. rec["text_head"] if present (newer consolidate runs)
  2. else re-decode chunk #i from --chunks (aligns when no chunks were skipped)

Usage:
  python scripts/verify_memories.py \
      --memories memories-deepweb-pilot-gpu-v2.jsonl \
      --chunks data-mix/corpus-deepweb-train.jsonl \
      --out memories-verified.jsonl --limit 100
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

VERIFY_INSTR = (
    "You are a strict fact-checker. SOURCE TEXT:\n{text}\n\n"
    "Check each CLAIM below against the source text. For each, output exactly one "
    "line: 'N: SUPPORTED', 'N: UNSUPPORTED', or 'N: CORRECTED: <fixed claim>'.\n\n"
    "CLAIMS:\n{claims}\n"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="yulan-team/YuLan-Mini-Instruct")
    ap.add_argument("--memories", required=True)
    ap.add_argument("--chunks", default=None, help="input chunk jsonl for text re-decode")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--max-text-chars", type=int, default=6000)
    ap.add_argument("--max-new", type=int, default=160)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    print(f"device={dev} dtype={dtype}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.base)
    m = LoopedLlama.from_pretrained(args.base, num_loops=1, gate_mode="residual",
                                    torch_dtype=dtype).to(dev).eval()

    recs = [json.loads(l) for l in open(args.memories)]
    chunk_texts = None
    if args.chunks:
        chunk_texts = []
        with open(args.chunks) as f:
            for line in f:
                o = json.loads(line)
                chunk_texts.append(tok.decode(o["ids"][:3000], skip_special_tokens=True))

    out_f = open(args.out, "w")
    n_done = n_skipped = 0
    verdict_counts = {"SUPPORTED": 0, "UNSUPPORTED": 0, "CORRECTED": 0, "UNPARSED": 0}
    t0 = time.time()
    for i, rec in enumerate(recs):
        if n_done >= args.limit:
            break
        entries = rec.get("entries")
        if not entries:
            n_skipped += 1
            continue
        text = rec.get("text_head")
        if not text and chunk_texts is not None and i < len(chunk_texts):
            text = chunk_texts[i]
        if not text:
            n_skipped += 1
            continue
        text = text[:args.max_text_chars]
        claims = "\n".join(f"{j+1}. {e}" for j, e in enumerate(entries[:5]))
        prompt_txt = tok.apply_chat_template(
            [{"role": "user", "content": VERIFY_INSTR.format(text=text, claims=claims)}],
            tokenize=False, add_generation_prompt=True)
        pids = tok(prompt_txt, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
        with torch.no_grad():
            out_ids = m.generate(pids, max_new_tokens=args.max_new, do_sample=False)
        resp = tok.decode(out_ids[0, pids.shape[1]:], skip_special_tokens=True).strip()

        verdicts = []
        seen_idx = set()
        for line in resp.splitlines():
            nm = re.match(r"^\s*(\d+)\s*[\.\):\-]?", line)
            km = re.search(r"\b(SUPPORTED|UNSUPPORTED|CORRECTED)\b", line, re.IGNORECASE)
            if nm and km:
                n = int(nm.group(1))
                if n - 1 in seen_idx or not (0 <= n - 1 < min(len(entries), 5)):
                    continue
                seen_idx.add(n - 1)
                verdict = km.group(1).upper()
                if verdict == "CORRECTED":
                    rest = line[km.end():].strip(" :—-")
                    verdicts.append({"entry_idx": n - 1,
                                     "verdict": "CORRECTED: " + rest if rest else "CORRECTED"})
                else:
                    verdicts.append({"entry_idx": n - 1, "verdict": verdict})
                verdict_counts[verdict.split(":")[0]] = verdict_counts.get(verdict.split(":")[0], 0) + 1
        # count unparsed entries
        got = {v["entry_idx"] for v in verdicts}
        verdict_counts["UNPARSED"] += sum(1 for j in range(min(len(entries), 5)) if j not in got)

        rec_out = dict(rec)
        rec_out["verdicts"] = verdicts
        rec_out["verify_response"] = resp
        out_f.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
        out_f.flush()
        n_done += 1
        if n_done % 10 == 0:
            print(f"{n_done} records verified ({time.time()-t0:.0f}s)", flush=True)
    out_f.close()
    print(f"done: {n_done} verified (skipped {n_skipped} no-entries) → {args.out}")
    print(f"verdicts: {verdict_counts}")


if __name__ == "__main__":
    main()