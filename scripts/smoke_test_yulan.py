"""Real-model smoke test: YuLan-Mini-Instruct wrapped as a looped transformer.

Runs on CPU (bf16). Compares, on a fixed probe text:
  - baseline       : unlooped checkpoint (56 layer executions)
  - loop-full x2   : all 56 layers twice, residual mode (112 executions)
  - loop-upper x2  : layers 28..55 twice, residual mode (84 executions)
  - loop-upper x2 gated: same, gated mode, gate=0 (== baseline at init)

Metrics: per-token NLL (proxy for perplexity) on the probe text + one greedy
generation per config. Usage:

    python scripts/smoke_test_yulan.py [--model /root/models/YuLan-Mini-Instruct]
                                       [--probe-tokens 768] [--gen-tokens 96]
"""
import argparse
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformers import AutoTokenizer
from yulan_loop import LoopedLlama

# Fixed probe text (public-domain-ish encyclopedia + code + math mix, ~1.5k tokens)
PROBE_TEXT = (
    "The transformer architecture, introduced in the paper Attention Is All You Need, "
    "replaced recurrent networks with self-attention, allowing every position in a sequence "
    "to attend to every other position in constant sequential steps. Multi-head attention "
    "projects queries, keys and values into several subspaces so that the model can attend "
    "to information from different representation subspaces at different positions. "
    "Rotary position embedding, or RoPE, encodes absolute position information into the "
    "rotation of query and key vectors, which gives the attention mechanism a notion of "
    "relative distance without adding parameters. Grouped-query attention reduces the "
    "number of key-value heads while keeping the number of query heads, shrinking the "
    "key-value cache during inference at a small quality cost. "
    "def softmax(x):\n    m = max(x)\n    e = [math.exp(v - m) for v in x]\n    s = sum(e)\n"
    "    return [v / s for v in e]\n"
    "Let f(x) = 3x^2 + 2x - 5. Then f'(x) = 6x + 2, and the definite integral of f from 0 "
    "to 2 equals the integral of 3x^2 plus 2x minus 5, which is x^3 + x^2 - 5x evaluated "
    "from 0 to 2, giving 8 + 4 - 10 = 2. The fundamental theorem of calculus connects "
    "differentiation and integration: if F is an antiderivative of f on [a, b], then the "
    "integral of f from a to b equals F(b) minus F(a). "
    "In machine learning, cross-entropy loss measures the difference between two "
    "probability distributions. For a classification task with one-hot labels, the loss "
    "reduces to the negative log-likelihood of the correct class. Gradient descent "
    "minimizes the loss by moving parameters in the direction opposite to the gradient, "
    "and Adam adapts the learning rate per parameter using running estimates of the first "
    "and second moments of the gradient. Learning-rate warmup and cosine decay are common "
    "schedules for stabilizing large-model training. "
)

PROMPTS = [
    "Question: What is the capital of Indonesia?\nAnswer:",
    "Explain in two sentences why rotary position embeddings generalize to longer contexts.",
    "Write a Python function that returns the nth Fibonacci number iteratively.",
]


def nll(model, tokenizer, text, max_len, device):
    """Per-token NLL over `text` (single no-cache forward, or windowed if > max_len)."""
    enc = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    total_nll, total_tok = 0.0, 0
    if enc.shape[1] <= max_len:
        chunks = [enc]
    else:
        chunks = [enc[:, i : i + max_len] for i in range(0, enc.shape[1] - 1, max_len)]
    for chunk in chunks:
        if chunk.shape[1] < 2:
            break
        with torch.no_grad():
            logits = model(input_ids=chunk).logits[:, :-1, :]
        tgt = chunk[:, 1:]
        lp = torch.log_softmax(logits.float(), dim=-1)
        nll_vals = -lp.gather(2, tgt.unsqueeze(-1)).squeeze(-1)
        total_nll += nll_vals.sum().item()
        total_tok += tgt.numel()
    return total_nll / max(total_tok, 1), total_tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/models/YuLan-Mini-Instruct")
    ap.add_argument("--probe-tokens", type=int, default=768)
    ap.add_argument("--gen-tokens", type=int, default=96)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    tok = AutoTokenizer.from_pretrained(args.model)
    print(f"tokenizer vocab={tok.vocab_size}, loading base from {args.model} ...")
    t0 = time.time()
    base_loader = lambda **kw: LoopedLlama.from_pretrained(args.model, torch_dtype=torch.bfloat16, **kw)

    configs = {
        "baseline":       dict(num_loops=1, loop_start=0, loop_end=56, gate_mode="residual"),
        "loop-full-x2":   dict(num_loops=2, loop_start=0, loop_end=56, gate_mode="residual"),
        "loop-upper-x2":  dict(num_loops=2, loop_start=28, loop_end=56, gate_mode="residual"),
        "loop-upper-x2-gated(g=0)": dict(num_loops=2, loop_start=28, loop_end=56,
                                         gate_mode="gated", gate_init=0.0),
    }

    results = {}
    for name, kw in configs.items():
        m = base_loader(**kw).to(device).eval()
        n_exec = kw["loop_start"] + (kw["loop_end"] - kw["loop_start"]) * kw["num_loops"] + (56 - kw["loop_end"])
        t1 = time.time()
        enc = tok(PROBE_TEXT, add_special_tokens=False)["input_ids"][: args.probe_tokens]
        prompt_text = tok.decode(enc)
        nll_val, n_tok = nll(m, tok, prompt_text, 512, device)
        gens = []
        for p in PROMPTS:
            ids = tok(p, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
            out = m.generate(ids, max_new_tokens=args.gen_tokens, do_sample=False)
            gens.append(tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True))
        dt = time.time() - t1
        results[name] = dict(nll=nll_val, ppl=math.exp(nll_val), n_exec=n_exec, secs=dt, gens=gens)
        print(f"\n=== {name} ===  layer-executions/forward: {n_exec}  "
              f"probe NLL {nll_val:.4f} (ppl {math.exp(nll_val):.2f}) over {n_tok} tok, {dt:.1f}s")
        for p, g in zip(PROMPTS, gens):
            print(f"  Q: {p[:60]}")
            print(f"  A: {g[:220].strip()}")
        del m
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    print("\nsummary:")
    for name, r in results.items():
        print(f"  {name:28s} ppl={r['ppl']:8.2f}  exec={r['n_exec']:3d}  {r['secs']:.0f}s")


if __name__ == "__main__":
    main()