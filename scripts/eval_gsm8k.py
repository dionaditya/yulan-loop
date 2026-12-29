"""Evaluate reasoning accuracy: gsm8k test exact-match, baseline vs adapted.

Greedy generation, answer extracted after the last "####" (gsm8k convention,
fallback: last number in the output). Reports accuracy + saves a JSON report.

Usage:
  # baseline only:
  python scripts/eval_gsm8k.py --base yulan-team/YuLan-Mini-Instruct --limit 300
  # baseline + adapted (adapter dir with adapter/, loop_gates.pt, loop_config.json):
  python scripts/eval_gsm8k.py --base ... --ckpt out/yulan-loop-reasoning --limit 300
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformers import AutoTokenizer
from datasets import load_dataset
from yulan_loop import LoopedLlama

INSTR = ("Solve the problem step by step. "
         "End your answer with the format: #### <number>")

# Fixed probe text for the NLL mini-benchmark (same style as smoke_test_yulan)
PROBE_TEXT = (
    "The transformer architecture, introduced in the paper Attention Is All You Need, "
    "replaced recurrent networks with self-attention, allowing every position in a "
    "sequence to attend to every other position. Rotary position embedding encodes "
    "absolute position information into the rotation of query and key vectors. "
    "def softmax(x):\n    m = max(x)\n    e = [math.exp(v - m) for v in x]\n    s = sum(e)\n"
    "    return [v / s for v in e]\n"
    "Let f(x) = 3x^2 + 2x - 5. Then f'(x) = 6x + 2, and the definite integral of f from 0 "
    "to 2 equals 8 + 4 - 10 = 2. The fundamental theorem of calculus connects "
    "differentiation and integration. "
    "In machine learning, cross-entropy loss measures the difference between two "
    "probability distributions; gradient descent minimizes the loss by moving parameters "
    "opposite to the gradient, and Adam adapts the learning rate per parameter."
)


def extract_answer(text: str) -> str:
    if "####" in text:
        tail = text.split("####")[-1].strip()
        m = re.search(r"-?\d[\d,]*", tail)
        if m:
            return m.group(0).replace(",", "")
    nums = re.findall(r"-?\d[\d,]*", text)
    return nums[-1].replace(",", "") if nums else ""


def num_eq(a: str, b: str) -> bool:
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return a.strip() == b.strip()


def load_adapted(base_id: str, ckpt_dir: Path, dtype):
    from peft import PeftModel
    lc = json.loads((ckpt_dir / "loop_config.json").read_text())
    m = LoopedLlama.from_pretrained(
        base_id, num_loops=lc["num_loops"], loop_start=lc["loop_start"],
        loop_end=lc["loop_end"], gate_mode=lc.get("gate_mode", "gated"),
        torch_dtype=dtype)
    m = PeftModel.from_pretrained(m, str(ckpt_dir / "adapter"))
    gates = torch.load(ckpt_dir / "loop_gates.pt", map_location="cpu")
    sd = dict(m.named_parameters())
    for k, v in gates.items():
        target = sd.get(k)
        if target is None:  # suffix fallback across peft naming
            for kk, vv in sd.items():
                if kk.endswith(k) or k.endswith(kk):
                    target = vv
                    break
        if target is not None:
            target.data.copy_(v.to(target.dtype))
    return m


def evaluate(model, tok, problems, max_new, device, dtype):
    correct, rows = 0, []
    t0 = time.time()
    for i, (q, gold) in enumerate(problems):
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": f"{q}\n\n{INSTR}"}],
            tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
        out = model.generate(ids, max_new_tokens=max_new, do_sample=False)
        text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        pred = extract_answer(text)
        ok = num_eq(pred, gold)
        correct += ok
        rows.append({"q": q, "gold": gold, "pred": pred, "ok": ok,
                     "output": text[:400]})
        if (i + 1) % 25 == 0:
            print(f"  [{i+1}/{len(problems)}] acc {correct/(i+1):.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    acc = correct / max(len(problems), 1)
    return acc, correct, rows, time.time() - t0


def probe_nll(model, tok, max_len=512, device=None):
    """Per-token NLL on the fixed probe text (mini-benchmark)."""
    import math as _math
    device = device or next(model.parameters()).device
    enc = tok(PROBE_TEXT, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    if enc.shape[1] > max_len:
        enc = enc[:, :max_len]
    with torch.no_grad():
        logits = model(input_ids=enc).logits[:, :-1, :].float()
    tgt = enc[:, 1:]
    lp = torch.log_softmax(logits, dim=-1)
    nll = -lp.gather(2, tgt.unsqueeze(-1)).squeeze(-1).mean().item()
    return nll, _math.exp(nll), int(tgt.numel())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--ckpt", default=None, help="adapted checkpoint dir (adapter+gates+config)")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--samples", type=int, default=10, help="store N example outputs in the report")
    ap.add_argument("--probe", action="store_true", help="also run the fixed-text NLL probe")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None, help="write JSON report here")
    args = ap.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda":
        dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    else:
        dtype = torch.float32
    tok = AutoTokenizer.from_pretrained(args.base)

    ds = load_dataset("openai/gsm8k", "main", split="test")
    problems = [(r["question"], r["answer"].split("####")[-1].strip().replace(",", ""))
                for r in ds.select(range(min(args.limit, len(ds))))]

    report = {"base": args.base, "ckpt": args.ckpt, "limit": len(problems)}
    for name, ckpt in [("baseline", None), ("adapted", args.ckpt)]:
        if name == "adapted" and not ckpt:
            continue
        print(f"=== eval {name} ===", flush=True)
        m = (load_adapted(args.base, Path(ckpt), dtype) if ckpt
             else LoopedLlama.from_pretrained(args.base, num_loops=1,
                                              gate_mode="residual", torch_dtype=dtype))
        m = m.to(device).eval()
        acc, correct, rows, secs = evaluate(m, tok, problems, args.max_new, device, dtype)
        report[name] = {"accuracy": acc, "correct": correct, "total": len(problems),
                        "seconds": round(secs, 1),
                        "samples": [r for r in rows if r["ok"]][: args.samples // 2]
                                   + [r for r in rows if not r["ok"]][: args.samples // 2]}
        if args.probe:
            nll, ppl, n = probe_nll(m, tok, device=device)
            report[name]["probe_nll"] = round(nll, 4)
            report[name]["probe_ppl"] = round(ppl, 2)
            report[name]["probe_tokens"] = n
            print(f"{name}: probe NLL {nll:.4f} (ppl {ppl:.2f})", flush=True)
        print(f"{name}: {correct}/{len(problems)} = {acc:.3f} ({secs:.0f}s)", flush=True)
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"report -> {args.out}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()