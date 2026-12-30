#!/usr/bin/env python3
"""reprocess_memories.py — re-extract clean memory entries from saved raw responses.

The writer run stores the raw `response` text per chunk. This tool re-applies the
robust extractor (fenced JSON / bare JSON / numbered lists / dict-normalization)
to those saved responses and writes a cleaned jsonl — no model, no compute wasted.
Use after a consolidate run to recover records the strict parser missed and to
normalize dict-shaped entries ({'string': x} -> x) to plain strings.
"""
import argparse
import json
import re


def _norm_entry(e):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", required=True, dest="inp")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(args.inp) if l.strip()]
    recovered = normalized = 0
    out = []
    for r in recs:
        old = r.get("entries")
        old_ok = bool(old) and isinstance(old, list) and len(old) > 0
        new = extract_entries(r.get("response", ""))
        new_ok = isinstance(new, list) and len(new) > 0
        if new_ok and not old_ok:
            recovered += 1
        if new_ok and isinstance(old, list) and any(isinstance(e, dict) for e in old):
            normalized += 1
        r2 = dict(r)
        r2["entries"] = new
        r2["parse_ok"] = new_ok
        out.append(r2)

    with open(args.out, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    ok = sum(1 for r in out if r["parse_ok"])
    total_entries = sum(len(r["entries"]) for r in out if r["parse_ok"])
    print(f"reprocessed {len(out)} records -> {ok} parse_ok "
          f"(recovered {recovered}, normalized {normalized}) | {total_entries} entries")


if __name__ == "__main__":
    main()