#!/usr/bin/env python3
"""build_corpus_mix.py — deepweb corpus → pre-tokenized LM chunks for mid-training.

Streams corpus-consolidated.jsonl, tokenizes with the YuLan tokenizer, splits each
record into contiguous <=window token chunks (no truncation of chat samples — this
is raw-LM chunking: each chunk is a valid continuation window), and samples records
in random order until the target token budget is reached.

Output (pre-tokenized, trainer-native ids+mask format):
  <out-dir>/corpus-deepweb-train.jsonl   {"ids": [...], "mask": [[0, n]], "src": "deepweb", "cat": ...}
  <out-dir>/corpus-deepweb-valid.jsonl   held-out chunks for NLL probes (never trained on)

Usage:
  python scripts/build_corpus_mix.py --corpus /root/deepweb-corpus/corpus-consolidated.jsonl \
      --tokenizer /root/models/YuLan-Mini-Instruct --out-dir ./data-mix \
      --target-tokens 125000000 --window 4096 --min-chunk 512 --valid-chunks 500
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/root/deepweb-corpus/corpus-consolidated.jsonl")
    ap.add_argument("--tokenizer", default="/root/models/YuLan-Mini-Instruct")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--target-tokens", type=int, default=125_000_000)
    ap.add_argument("--window", type=int, default=4096)
    ap.add_argument("--min-chunk", type=int, default=512)
    ap.add_argument("--valid-chunks", type=int, default=500,
                    help="held-out chunks (≈valid-chunks*window tokens) written to the valid file")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    t0 = time.time()

    # --- pass 1: byte-offset index (ordering only; category read in pass 2) ---
    print("pass 1: indexing records…", flush=True)
    records = []  # (offset, nbytes)
    with open(args.corpus, "rb") as f:
        while True:
            off = f.tell()
            line = f.readline()
            if not line:
                break
            records.append((off, len(line)))
    print(f"  {len(records)} records indexed ({time.time()-t0:.0f}s)", flush=True)

    rng = random.Random(args.seed)
    order = list(range(len(records)))
    rng.shuffle(order)

    # --- pass 2: tokenize + chunk in random order until budget ---
    train_path = out / "corpus-deepweb-train.jsonl"
    valid_path = out / "corpus-deepweb-valid.jsonl"
    tok_total = 0
    chunks_train = chunks_valid = 0
    cat_counts = {}
    dropped_short = 0
    recs_read = 0

    ft = open(valid_path, "w") if args.valid_chunks else None
    with open(train_path, "w") as ftr, open(args.corpus, "rb") as f:
        for idx in order:
            if tok_total >= args.target_tokens:
                break
            off, nbytes = records[idx]
            f.seek(off)
            try:
                rec = json.loads(f.readline())
            except Exception:
                continue
            cat = rec.get("category", "unknown")
            text = rec.get("text") or ""
            if not text or len(text) < args.min_chunk * 2:  # skip stubs early
                continue
            recs_read += 1
            ids = tok(text, add_special_tokens=False)["input_ids"]
            # contiguous chunks; trailing fragment kept only if >= min-chunk
            n_chunks = len(ids) // args.window
            for c in range(n_chunks + 1):
                start = c * args.window
                end = min(start + args.window, len(ids))
                clen = end - start
                if clen < args.min_chunk:
                    dropped_short += 1
                    continue
                is_valid = ft is not None and chunks_valid < args.valid_chunks
                if is_valid:
                    chunks_valid += 1
                    ft.write(json.dumps({"ids": ids[start:end],
                                         "mask": [[0, clen]], "src": "deepweb-valid",
                                         "cat": cat}) + "\n")
                else:
                    chunks_train += 1
                    tok_total += clen
                    cat_counts[cat] = cat_counts.get(cat, 0) + 1
                    ftr.write(json.dumps({"ids": ids[start:end],
                                          "mask": [[0, clen]], "src": "deepweb",
                                          "cat": cat}) + "\n")
                    if chunks_train % 5000 == 0:
                        ftr.flush()
                        print(f"  {chunks_train} chunks, {tok_total/1e6:.1f}M tokens "
                              f"({time.time()-t0:.0f}s)", flush=True)
            if recs_read % 200 == 0:
                print(f"  …{recs_read} records read", flush=True)
    if ft:
        ft.close()

    manifest = {
        "records_indexed": len(records), "records_read": recs_read,
        "chunks_train": chunks_train, "chunks_valid": chunks_valid,
        "train_tokens": tok_total, "valid_tokens": chunks_valid * args.window,
        "dropped_short_chunks": dropped_short,
        "by_category": cat_counts, "build_seconds": round(time.time() - t0, 1),
    }
    (out / "corpus-manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()