#!/usr/bin/env python3
"""sample_gen.py — baseline vs looped+LoRA prompt outputs for the HF README.

Usage: python scripts/sample_gen.py [ckpt_dir] [out.json]
Loads the base instruct model twice (baseline arm, adapted arm), generates
greedy outputs for a fixed prompt set, writes JSON.
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformers import AutoTokenizer
from peft import PeftModel
from yulan_loop import LoopedLlama

BASE = "yulan-team/YuLan-Mini-Instruct"
CKPT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("out/arm-looped")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("samples.json")

PROMPTS = [
    ("math-reasoning",
     "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning "
     "and bakes muffins for her friends every day with four. She sells the remainder "
     "at the farmers' market daily for $2 per fresh duck egg. How much in dollars does "
     "she make every day at the farmers' market?"),
    ("math-reasoning",
     "A store had 40 laptops. During the first week, they sold 50% of all laptops. "
     "During the second week, they sold 30% of the remainder. How many laptops are "
     "remaining?"),
    ("code",
     "Write a Python function that returns the n-th Fibonacci number using memoization."),
    ("chat",
     "Explain in two sentences why the sky appears blue during the day."),
    ("knowledge",
     "Summarize the historical significance of the Silk Road in three bullet points."),
    ("riddle",
     "If 3 machines make 3 widgets in 3 minutes, how long would 100 machines take to "
     "make 100 widgets?"),
]


def gen(m, tok, prompt, dev, max_new=220):
    msgs = [{"role": "user", "content": prompt}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(p, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
    with torch.no_grad():
        out = m.generate(ids, max_new_tokens=max_new, do_sample=False)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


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


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    print(f"device={dev} dtype={dtype}", flush=True)
    tok = AutoTokenizer.from_pretrained(BASE)

    # --- baseline arm: unlooped base, no adapter ---
    m = LoopedLlama.from_pretrained(BASE, num_loops=1, gate_mode="residual",
                                    torch_dtype=dtype).to(dev).eval()
    baseline = {}
    for _, p in PROMPTS:
        baseline[p] = gen(m, tok, p, dev)
        print("baseline done:", p[:50], flush=True)
    del m
    if dev == "cuda":
        torch.cuda.empty_cache()

    # --- adapted arm: looped x2 [28,56) gated + LoRA + trained gates ---
    lc = json.loads((CKPT / "loop_config.json").read_text())
    m = LoopedLlama.from_pretrained(
        BASE, num_loops=lc["num_loops"], loop_start=lc["loop_start"],
        loop_end=lc["loop_end"], gate_mode=lc.get("gate_mode", "gated"),
        torch_dtype=dtype)
    m = PeftModel.from_pretrained(m, str(CKPT / "adapter"))
    load_gates(m, CKPT / "loop_gates.pt")
    gate_means = {k: round(float(v.detach().float().flatten().mean()), 4)
                  for k, v in m.named_parameters() if "loop_gates" in k}
    print("gate means:", gate_means, flush=True)
    m = m.to(dev).eval()
    adapted = {}
    for _, p in PROMPTS:
        adapted[p] = gen(m, tok, p, dev)
        print("adapted done:", p[:50], flush=True)

    recs = [{"category": c, "prompt": p,
             "baseline": baseline[p], "adapted": adapted[p]} for c, p in PROMPTS]
    OUT.write_text(json.dumps({"base": BASE, "loop_config": lc,
                               "gate_means": gate_means, "samples": recs}, indent=2))
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()