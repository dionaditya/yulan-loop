"""Pre-build reasoning SFT data for looped-adapter training.

Streams the LFM3 21-source suite (or the small reasoning registry), renders the
target tokenizer's chat template, computes assistant-only loss masks, and writes
pre-tokenised jsonl the trainer reads directly — so tokenisation happens once,
off the GPU box.

Outputs (in --out-dir):
  train.jsonl / valid.jsonl   {"ids": [...], "mask": [[s,e],...], "src": key}
  manifest.json               per-source counts + drop stats + token totals

Usage:
  python scripts/prepare_data.py --tokenizer /root/models/YuLan-Mini-Instruct \
      --out-dir ./data --suite lfm3 --rows-per-source 4000 --valid-rows 400 \
      --max-len 4096
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="/root/models/YuLan-Mini-Instruct")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--suite", default="lfm3", choices=["lfm3", "reasoning"])
    ap.add_argument("--keys", default=None, help="comma list of source keys (default: all)")
    ap.add_argument("--rows-per-source", type=int, default=4000)
    ap.add_argument("--valid-rows", type=int, default=400)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    t0 = time.time()
    keys = [k.strip() for k in args.keys.split(",")] if args.keys else None

    if args.suite == "lfm3":
        from yulan_loop.lfm3_data import build_lfm3_samples, ALL_KEYS
        # build with valid rows included: build once with extra rows, then split
        samples = build_lfm3_samples(tok, keys=keys,
                                     rows_per_source=args.rows_per_source + args.valid_rows,
                                     max_len=args.max_len, seed=args.seed)
    else:
        from yulan_loop.reasoning_data import build_reasoning_samples
        samples = build_reasoning_samples(tok, sources=args.keys or "reasoning",
                                          rows_per_source=args.rows_per_source + args.valid_rows,
                                          seed=args.seed, max_len=args.max_len)

    rng = random.Random(args.seed)
    rng.shuffle(samples)
    valid = samples[: args.valid_rows]
    train = samples[args.valid_rows :]

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def dump(rows, path):
        with open(path, "w") as fh:
            for ids, mask in rows:
                spans, s = [], None
                for j, m in enumerate(mask):
                    if m and s is None:
                        s = j
                    elif not m and s is not None:
                        spans.append([s, j]); s = None
                if s is not None:
                    spans.append([s, len(mask)])
                fh.write(json.dumps({"ids": ids, "mask": spans}) + "\n")

    dump(train, out / "train.jsonl")
    dump(valid, out / "valid.jsonl")

    n_tok = sum(len(i) for i, _ in train)
    n_loss = sum(sum(m) for _, m in train)
    manifest = {
        "suite": args.suite, "rows_per_source": args.rows_per_source,
        "max_len": args.max_len, "train_rows": len(train), "valid_rows": len(valid),
        "train_tokens": n_tok, "train_loss_tokens": n_loss,
        "build_seconds": round(time.time() - t0, 1),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nwrote {len(train)} train + {len(valid)} valid rows to {out}")
    print(f"tokens: {n_tok:,} total, {n_loss:,} loss | {manifest['build_seconds']}s")


if __name__ == "__main__":
    main()