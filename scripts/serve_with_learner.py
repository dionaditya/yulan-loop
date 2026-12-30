#!/usr/bin/env python3
"""serve_with_learner.py — one-shot CPU demo: serve the model WITH learner memories injected.

Retrieves the learner memories most relevant to the question (keyword overlap),
injects them into the system context, and generates an answer. This is the
'retrieve' stage of the Learner-1 pattern: the model 'knows' the corpus by
reading distilled memories into context — no weight baking.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yulan_loop import LoopedLlama


def retrieve(memories, question, top_k):
    q_words = [w.strip("?,.!") for w in question.lower().split() if len(w) > 3]
    scored = []
    for e in memories:
        el = e.lower()
        score = sum(1 for w in q_words if w in el)
        scored.append((score, e))
    scored.sort(key=lambda x: -x[0])
    top = [e for s, e in scored[:top_k] if s > 0]
    if not top:
        top = [e for _, e in scored[:top_k]]
    return top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="yulan-team/YuLan-Mini-Instruct")
    ap.add_argument("--memories", required=True)
    ap.add_argument("--question", required=True)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=150)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    print(f"loading model on {dev} (dtype={dtype})...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.base)
    model = LoopedLlama.from_pretrained(args.base, num_loops=1, gate_mode="residual",
                                        torch_dtype=dtype).to(dev).eval()

    recs = [json.loads(l) for l in open(args.memories)]
    memories = []
    for r in recs:
        for e in (r.get("entries") or []):
            memories.append(e)
    print(f"loaded {len(memories)} learner memories", flush=True)

    top = retrieve(memories, args.question, args.top_k)
    memory_block = "\n".join(f"- {e}" for e in top)
    system = ("You are a helpful assistant. Use the memories below (distilled from a corpus) "
              "to inform your answer. If they are relevant, use them; otherwise answer generally.\n\n"
              f"MEMORIES:\n{memory_block}\n")
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": args.question},
    ]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    pids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
    print(f"prompt tokens: {pids.shape[1]}, generating...", flush=True)
    with torch.no_grad():
        out_ids = model.generate(pids, max_new_tokens=args.max_new, do_sample=False)
    answer = tok.decode(out_ids[0, pids.shape[1]:], skip_special_tokens=True).strip()

    print("\n===== QUESTION =====")
    print(args.question)
    print("\n===== INJECTED LEARNER MEMORIES =====")
    print(memory_block)
    print("\n===== MODEL ANSWER =====")
    print(answer)


if __name__ == "__main__":
    main()