"""Interactive chat with looped + adapted YuLan-Mini on Apple Silicon (MPS).

Loads the base checkpoint, applies the LoRA adapter + loop gates, and chats
with the looped model. Two ways to get the adapter:

  --hf dionaditya/yulan-mini-loop-reasoning-lora   (auto-download from HF)
  --ckpt <dir>                                     (local dir with adapter/,
                                                    loop_gates.pt, loop_config.json)

Falls back to the unlooped base when neither is given.
One-shot mode: --prompt "question" generates a single response and exits.

Note: the llama.cpp/GGUF route would need a loop-aware port (like PR #32588
for SenseNova-Loop); until then this runs transformers + peft on MPS.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformers import AutoTokenizer
from peft import PeftModel
from yulan_loop import LoopedLlama


def load_gates(model, gates_path: Path) -> None:
    gates = torch.load(gates_path, map_location="cpu")
    sd = dict(model.named_parameters())
    for k, v in gates.items():
        target = sd.get(k)
        if target is None:
            for kk, vv in sd.items():
                if kk.endswith(k) or k.endswith(kk):
                    target = vv
                    break
        if target is not None:
            target.data.copy_(v.to(target.dtype))


def fetch_hf(repo_id: str) -> Path:
    from huggingface_hub import snapshot_download
    cache = Path.home() / ".cache" / "yulan-loop-adapter" / repo_id.replace("/", "__")
    snapshot_download(repo_id, repo_type="model",
                      allow_patterns=["adapter/*", "loop_gates.pt", "loop_config.json"],
                      local_dir=cache)
    return cache


def pick_dtype(arg: str, dev: str) -> torch.dtype:
    if arg != "auto":
        return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[arg]
    return torch.bfloat16 if dev == "mps" else torch.float32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="yulan-team/YuLan-Mini-Instruct")
    ap.add_argument("--hf", default=None, help="HF repo id to auto-download the adapter from")
    ap.add_argument("--ckpt", default=None, help="local adapter dir (adapter/ + loop_gates.pt + loop_config.json)")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    ap.add_argument("--prompt", default=None, help="one-shot: generate a single response and exit")
    args = ap.parse_args()

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = pick_dtype(args.dtype, dev)
    tok = AutoTokenizer.from_pretrained(args.base)

    ckpt = Path(args.ckpt) if args.ckpt else (fetch_hf(args.hf) if args.hf else None)
    if ckpt and (ckpt / "loop_config.json").exists():
        lc = json.loads((ckpt / "loop_config.json").read_text())
        m = LoopedLlama.from_pretrained(
            args.base, num_loops=lc["num_loops"], loop_start=lc["loop_start"],
            loop_end=lc["loop_end"], gate_mode=lc.get("gate_mode", "gated"),
            torch_dtype=dtype)
        m = PeftModel.from_pretrained(m, str(ckpt / "adapter"))
        if (ckpt / "loop_gates.pt").exists():
            load_gates(m, ckpt / "loop_gates.pt")
        print(f"looped x{lc['num_loops']} [{lc['loop_start']},{lc['loop_end']}) "
              f"{lc.get('gate_mode')} | LoRA r{lc.get('lora_r')} | step {lc.get('step')}")
    else:
        m = LoopedLlama.from_pretrained(args.base, num_loops=1, gate_mode="residual",
                                        torch_dtype=dtype)
        print("unlooped base (no adapter)")

    m = m.to(dev).eval()
    gates = {k: [round(x, 4) for x in v.detach().flatten().tolist()]
             for k, v in m.named_parameters() if "loop_gates" in k}
    if gates:
        print("gates:", gates)
    mode = "one-shot" if args.prompt else "chat; '/reset' clears history, Ctrl-D exits"
    print(f"device={dev} dtype={dtype} — {mode}\n")

    def generate(msgs):
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
        do_sample = args.temperature > 0
        with torch.no_grad():
            out = m.generate(ids, max_new_tokens=args.max_new, do_sample=do_sample,
                             temperature=max(args.temperature, 1e-5))
        return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()

    if args.prompt:
        print(generate([{"role": "user", "content": args.prompt}]))
        return

    msgs = []
    while True:
        try:
            line = input("you: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line == "/reset":
            msgs = []
            print("(history cleared)")
            continue
        msgs.append({"role": "user", "content": line})
        text = generate(msgs)
        msgs.append({"role": "assistant", "content": text})
        print(f"\nbot: {text}\n", flush=True)


if __name__ == "__main__":
    main()