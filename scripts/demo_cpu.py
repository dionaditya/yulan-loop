"""CPU prompt & output demo for looped YuLan-Mini.

Generates answers on CPU (bf16) for a list of prompts, optionally side-by-side
with the unlooped baseline. Supports gated-mode gate override so you can feel
what the loop gate does before any adaptation training.

Examples
--------
    # baseline vs looped-upper-half x2 (residual), 3 built-in prompts:
    python scripts/demo_cpu.py

    # your own prompts, explicit loop config, gate override:
    python scripts/demo_cpu.py --prompts "1+1=?" "Why is the sky blue?" \
        --loops 2 --loop-start 28 --loop-end 56 --mode gated --gate 0.5 \
        --max-new 64 --compare-baseline
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformers import AutoTokenizer
from yulan_loop import LoopedLlama

DEFAULT_PROMPTS = [
    "Question: What is the capital of Indonesia?\nAnswer:",
    "Question: A train travels 120 km in 2 hours. Then it travels another 180 km in 3 hours. "
    "What is its average speed in km/h? Solve step by step.\nAnswer:",
    "Write a Python function that checks whether a word is a palindrome.",
]


def gen(model, tok, prompt, max_new, device):
    ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    t0 = time.time()
    out = model.generate(ids, max_new_tokens=max_new, do_sample=False)
    dt = time.time() - t0
    text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    return text, dt, out.shape[1] - ids.shape[1]


def build(args, model_path, gate_override=None):
    m = LoopedLlama.from_pretrained(
        model_path, num_loops=args.loops, loop_start=args.loop_start,
        loop_end=args.loop_end, gate_mode=args.mode, torch_dtype=torch.bfloat16)
    if gate_override is not None and args.mode == "gated":
        m.loop_gates.data.fill_(gate_override)
    return m.to(args.device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/models/YuLan-Mini-Instruct")
    ap.add_argument("--prompts", nargs="*", default=None)
    ap.add_argument("--loops", type=int, default=2)
    ap.add_argument("--loop-start", type=int, default=28)
    ap.add_argument("--loop-end", type=int, default=56)
    ap.add_argument("--mode", default="residual", choices=["residual", "gated"])
    ap.add_argument("--gate", type=float, default=None, help="override gated-mode gate value")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--compare-baseline", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    args.device = torch.device(args.device)

    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = args.prompts or DEFAULT_PROMPTS
    # instruct models: wrap bare questions in the chat template for quality
    use_chat = "Instruct" in args.model or "chat" in args.model.lower()

    def render(p):
        if use_chat and not p.startswith("<|"):
            return tok.apply_chat_template(
                [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        return p

    runs = []
    if args.compare_baseline:
        runs.append(("baseline (56 exec)", dict(num_loops=1, loop_start=0, loop_end=56,
                                                mode="residual"), None))
    label = (f"looped [{args.loop_start},{args.loop_end}) x{args.loops} {args.mode}"
             + (f" gate={args.gate}" if args.gate is not None else ""))
    runs.append((label, dict(num_loops=args.loops, loop_start=args.loop_start,
                             loop_end=args.loop_end, mode=args.mode), args.gate))

    for run_label, kw, gate_ov in runs:
        print(f"\n{'='*70}\n{run_label}\n{'='*70}", flush=True)
        m = build(args, args.model, gate_ov)
        n_exec = kw["loop_start"] + (kw["loop_end"] - kw["loop_start"]) * kw["num_loops"] \
            + (m.base.config.num_hidden_layers - kw["loop_end"])
        print(f"layer-executions per forward: {n_exec}", flush=True)
        for i, p in enumerate(prompts, 1):
            text, dt, n_new = gen(m, tok, render(p), args.max_new, args.device)
            print(f"\n--- prompt {i} ---\n{p}")
            print(f"--- output ({n_new} tok, {dt:.0f}s) ---\n{text.strip()}", flush=True)
        del m


if __name__ == "__main__":
    main()