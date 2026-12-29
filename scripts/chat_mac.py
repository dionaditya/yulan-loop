"""Interactive chat with looped + adapted YuLan-Mini on Apple Silicon (MPS).

Loads the base checkpoint, applies the LoRA adapter + loop gates from an HF
adapter dir (adapter/, loop_gates.pt, loop_config.json), and chats with the
looped model. Falls back to the unlooped base when no --ckpt is given.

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="yulan-team/YuLan-Mini-Instruct")
    ap.add_argument("--ckpt", default=None, help="adapter dir (adapter/ + loop_gates.pt + loop_config.json)")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16 if dev == "mps" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.base)

    ckpt = Path(args.ckpt) if args.ckpt else None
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
    print(f"device={dev} dtype={dtype} — chat; '/reset' clears history, Ctrl-D exits\n")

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
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
        do_sample = args.temperature > 0
        out = m.generate(ids, max_new_tokens=args.max_new, do_sample=do_sample,
                         temperature=max(args.temperature, 1e-5))
        text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
        msgs.append({"role": "assistant", "content": text})
        print(f"\nbot: {text}\n", flush=True)


if __name__ == "__main__":
    main()