#!/usr/bin/env python3
"""nll_probe.py — held-out deepweb-corpus NLL/PPL: baseline vs looped+LoRA adapted.

Reads pre-tokenized valid chunks ({"ids": [...], "mask": [[s,e],...]}), computes
mean causal-LM NLL per model over the loss-masked positions. Chunks are <= window,
never truncated.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformers import AutoTokenizer
from peft import PeftModel
from yulan_loop import LoopedLlama


def load_gates(model, gates_path):
    gates = torch.load(gates_path, map_location="cpu")
    sd = dict(model.named_parameters())
    for k, v in gates.items():
        t = sd.get(k)
        if t is None:
            for kk, vv in sd.items():
                if kk.endswith(k) or k.endswith(kk):
                    t = vv
                    break
        if t is not None:
            t.data.copy_(v.to(t.dtype))


def chunk_nll(model, ids, spans, device):
    x = torch.tensor([ids], device=device)
    with torch.no_grad():
        out = model(x, use_cache=False)
    logits = out.logits[0].float()
    n = len(ids)
    if n < 2:
        return 0.0, 0
    tgt = torch.tensor(ids[1:], device=device)
    logp = torch.log_softmax(logits[:-1], dim=-1)
    total, count = 0.0, 0
    for s, e in spans:
        lo = max(s - 1, 0)
        hi = min(e - 1, len(tgt))
        if hi <= lo:
            continue
        seg = logp[lo:hi]
        tseg = tgt[lo:hi]
        lp = seg.gather(1, tseg.unsqueeze(1)).squeeze(1)
        total += (-lp).sum().item()
        count += len(lp)
    return total, count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="yulan-team/YuLan-Mini-Instruct")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True, help="valid chunks jsonl (ids+mask)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-chunks", type=int, default=400)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    AutoTokenizer.from_pretrained(args.base)

    chunks = []
    with open(args.data) as f:
        for i, line in enumerate(f):
            if i >= args.max_chunks:
                break
            o = json.loads(line)
            ids = o["ids"]
            mask = o.get("mask") or [[0, len(ids)]]
            chunks.append((ids, mask))
    print(f"{len(chunks)} valid chunks", flush=True)

    lc = json.loads((Path(args.ckpt) / "loop_config.json").read_text())

    # baseline: unlooped base, no adapter
    m = LoopedLlama.from_pretrained(args.base, num_loops=1, gate_mode="residual",
                                    torch_dtype=dtype).to(device).eval()
    b_tot = b_cnt = 0
    for ids, spans in chunks:
        t, c = chunk_nll(m, ids, spans, device)
        b_tot += t
        b_cnt += c
    del m
    if device == "cuda":
        torch.cuda.empty_cache()

    # adapted: looped + LoRA + trained gates
    m = LoopedLlama.from_pretrained(
        args.base, num_loops=lc["num_loops"], loop_start=lc["loop_start"],
        loop_end=lc["loop_end"], gate_mode=lc.get("gate_mode", "gated"),
        torch_dtype=dtype)
    m = PeftModel.from_pretrained(m, str(Path(args.ckpt) / "adapter"))
    load_gates(m, Path(args.ckpt) / "loop_gates.pt")
    m = m.to(device).eval()
    a_tot = a_cnt = 0
    for ids, spans in chunks:
        t, c = chunk_nll(m, ids, spans, device)
        a_tot += t
        a_cnt += c

    report = {
        "chunks": len(chunks), "loss_tokens": b_cnt,
        "baseline": {"nll": round(b_tot / b_cnt, 4), "ppl": round(math.exp(b_tot / b_cnt), 2)},
        "adapted": {"nll": round(a_tot / a_cnt, 4), "ppl": round(math.exp(a_tot / a_cnt), 2)},
    }
    report["delta_nll"] = round(report["adapted"]["nll"] - report["baseline"]["nll"], 4)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()