#!/usr/bin/env python3
"""build_threejs_data.py — ccore/ThreeJS-3D-Scenes → trainer-native ids+mask samples.

Two treatments (window 4096, min 512 — same policy as the mix run):
  - rows whose full chat render fits the window  → chat SFT, assistant-only loss
  - longer rows → assistant code content chunked into <=window contiguous
    chunks, full-sequence loss (raw code continuation, like deepweb corpus)
reasoning_content (raw draft thinking) is skipped; the final code is the target.

Outputs:
  <out-dir>/threejs-train.jsonl   (drop into trainer data dir)
  <out-dir>/threejs-valid.jsonl   (held-out, never trained on)
  <out-dir>/threejs-manifest.json
"""
import argparse
import json
import time
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer


def chunk_ids(ids, window, min_chunk):
    n = len(ids)
    for c in range(n // window + 1):
        s = c * window
        e = min(s + window, n)
        if e - s >= min_chunk:
            yield ids[s:e]


def process_rows(rows, tok, window, min_tokens):
    out = []
    stats = {"rows": len(rows), "chat_rows": 0, "chat_loss_tokens": 0,
             "chunk_rows": 0, "chunk_tokens": 0, "skipped": 0,
             "prefix_mismatch": 0}
    for row in rows:
        msgs = row.get("messages")
        if isinstance(msgs, str):
            try:
                msgs = json.loads(msgs)
            except Exception:
                stats["skipped"] += 1
                continue
        conv = [{"role": m["role"], "content": m.get("content") or ""}
                for m in msgs
                if m.get("role") in ("system", "user", "assistant") and m.get("content")]
        if not conv or conv[-1]["role"] != "assistant":
            stats["skipped"] += 1
            continue
        assistant_content = conv[-1]["content"]
        prompt_msgs = conv[:-1]
        try:
            prompt_txt = tok.apply_chat_template(prompt_msgs, tokenize=False,
                                                 add_generation_prompt=True)
            full_txt = tok.apply_chat_template(conv, tokenize=False,
                                               add_generation_prompt=False)
        except Exception:
            stats["skipped"] += 1
            continue
        prompt_ids = tok(prompt_txt, add_special_tokens=False)["input_ids"]
        full_ids = tok(full_txt, add_special_tokens=False)["input_ids"]
        if len(full_ids) > window:
            code_ids = tok(assistant_content, add_special_tokens=False)["input_ids"]
            for ch in chunk_ids(code_ids, window, min_tokens):
                out.append({"ids": ch, "mask": [[0, len(ch)]], "src": "threejs-code"})
                stats["chunk_rows"] += 1
                stats["chunk_tokens"] += len(ch)
        elif len(full_ids) >= min_tokens:
            if full_ids[:len(prompt_ids)] != prompt_ids:
                stats["prefix_mismatch"] += 1
            s = min(len(prompt_ids), len(full_ids) - 1)
            out.append({"ids": full_ids, "mask": [[s, len(full_ids)]], "src": "threejs"})
            stats["chat_rows"] += 1
            stats["chat_loss_tokens"] += len(full_ids) - s
        else:
            stats["skipped"] += 1
    return out, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", default="/root/threejs-dataset")
    ap.add_argument("--tokenizer", default="/root/models/YuLan-Mini-Instruct")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--window", type=int, default=4096)
    ap.add_argument("--min-tokens", type=int, default=512)
    args = ap.parse_args()

    d = Path(args.dataset_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    t0 = time.time()

    train_files = sorted(d.glob("data/train-*.parquet"))
    valid_files = sorted(d.glob("data/validation-*.parquet"))
    print(f"train files: {[f.name for f in train_files]}", flush=True)

    train_rows = []
    for f in train_files:
        train_rows.extend(pq.read_table(f).to_pylist())
    print(f"train rows: {len(train_rows)} — tokenizing…", flush=True)
    samples, stats = process_rows(train_rows, tok, args.window, args.min_tokens)
    with open(out_dir / "threejs-train.jsonl", "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    print(f"train: {stats}", flush=True)

    if valid_files:
        valid_rows = []
        for f in valid_files:
            valid_rows.extend(pq.read_table(f).to_pylist())
        vsamples, vstats = process_rows(valid_rows, tok, args.window, args.min_tokens)
        with open(out_dir / "threejs-valid.jsonl", "w") as f:
            for s in vsamples:
                f.write(json.dumps(s) + "\n")
        print(f"valid: {vstats}", flush=True)
        stats["valid"] = vstats

    stats["build_seconds"] = round(time.time() - t0, 1)
    (out_dir / "threejs-manifest.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()