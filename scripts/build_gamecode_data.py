#!/usr/bin/env python3
"""build_gamecode_data.py — agagasf123123/threejs-gamecode-instruct-v3-ultra
→ trainer-native ids+mask chat samples.

The dataset has only 43 unique assistant contents across 45,936 rows (template
synthetic). Training as-is = memorizing 43 answers. Policy here:
  - group rows by assistant-content hash
  - keep up to --cap-per-answer prompt variants per unique answer
    (seeded shuffle within group for category/difficulty diversity)
  - optional --min-quality filter (default 4)
  - chat render must fit the window (all answers are ~300-500 tok; prompts short)
  - assistant-only loss mask (same semantics as LFM3 suite)

Outputs:
  <out-dir>/gamecode-train.jsonl
  <out-dir>/gamecode-valid.jsonl   (held-out)
  <out-dir>/gamecode-manifest.json
"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

from transformers import AutoTokenizer


def load_rows(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def dedupe(rows, cap, min_quality, seed):
    groups = {}
    for r in rows:
        if r.get("quality_score", 0) < min_quality:
            continue
        msgs = r.get("messages", [])
        assists = [m for m in msgs if m.get("role") == "assistant" and m.get("content")]
        if not assists:
            continue
        key = hashlib.sha1(assists[-1]["content"].encode()).hexdigest()[:12]
        groups.setdefault(key, []).append(r)
    rng = random.Random(seed)
    kept = []
    for key, grp in groups.items():
        rng.shuffle(grp)
        kept.extend(grp[:cap])
    return kept, len(groups)


def build_samples(rows, tok, window, min_tokens):
    out = []
    stats = {"rows_in": len(rows), "chat_rows": 0, "loss_tokens": 0,
             "too_long": 0, "too_short": 0, "skipped": 0, "prefix_mismatch": 0}
    for r in rows:
        conv = [{"role": m["role"], "content": m.get("content") or ""}
                for m in r.get("messages", [])
                if m.get("role") in ("system", "user", "assistant") and m.get("content")]
        if not conv or conv[-1]["role"] != "assistant":
            stats["skipped"] += 1
            continue
        try:
            prompt_txt = tok.apply_chat_template(conv[:-1], tokenize=False,
                                                 add_generation_prompt=True)
            full_txt = tok.apply_chat_template(conv, tokenize=False,
                                               add_generation_prompt=False)
        except Exception:
            stats["skipped"] += 1
            continue
        prompt_ids = tok(prompt_txt, add_special_tokens=False)["input_ids"]
        full_ids = tok(full_txt, add_special_tokens=False)["input_ids"]
        if len(full_ids) > window:
            stats["too_long"] += 1
            continue
        if len(full_ids) < min_tokens:
            stats["too_short"] += 1
            continue
        if full_ids[:len(prompt_ids)] != prompt_ids:
            stats["prefix_mismatch"] += 1
        s = min(len(prompt_ids), len(full_ids) - 1)
        out.append({"ids": full_ids, "mask": [[s, len(full_ids)]],
                    "src": "gamecode", "category": r.get("category", "?")})
        stats["chat_rows"] += 1
        stats["loss_tokens"] += len(full_ids) - s
    return out, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", default="/root/threejs-gamecode-dataset")
    ap.add_argument("--tokenizer", default="/root/models/YuLan-Mini-Instruct")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--window", type=int, default=4096)
    ap.add_argument("--min-tokens", type=int, default=512)
    ap.add_argument("--cap-per-answer", type=int, default=10)
    ap.add_argument("--min-quality", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    d = Path(args.dataset_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    t0 = time.time()

    train_rows = load_rows(d / "train.jsonl")
    kept, n_unique = dedupe(train_rows, args.cap_per_answer, args.min_quality, args.seed)
    print(f"train: {len(train_rows)} rows → {n_unique} unique answers → "
          f"{len(kept)} kept (cap {args.cap_per_answer}/answer, q>={args.min_quality})", flush=True)
    samples, stats = build_samples(kept, tok, args.window, args.min_tokens)
    with open(out_dir / "gamecode-train.jsonl", "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    stats["unique_answers"] = n_unique
    print(f"train built: {stats}", flush=True)

    val_rows = load_rows(d / "validation.jsonl")
    vkept, vn_unique = dedupe(val_rows, args.cap_per_answer, args.min_quality, args.seed)
    vsamples, vstats = build_samples(vkept, tok, args.window, args.min_tokens)
    with open(out_dir / "gamecode-valid.jsonl", "w") as f:
        for s in vsamples:
            f.write(json.dumps(s) + "\n")
    vstats["unique_answers"] = vn_unique
    print(f"valid built: {vstats}", flush=True)

    stats["valid"] = vstats
    stats["build_seconds"] = round(time.time() - t0, 1)
    (out_dir / "gamecode-manifest.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()