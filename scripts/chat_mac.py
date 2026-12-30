"""Interactive chat with looped + adapted YuLan-Mini on Apple Silicon (MPS).

Loads the base checkpoint, applies the LoRA adapter + loop gates, and chats
with the looped model. Two ways to get the adapter:

  --hf dionaditya/yulan-mini-loop-reasoning-lora   (auto-download from HF)
  --ckpt <dir>                                     (local dir with adapter/,
                                                    loop_gates.pt, loop_config.json)

Falls back to the unlooped base when neither is given.
One-shot mode: --prompt "question" generates a single response and exits.

Generation runs until EOS by default (--max-new is just a safety cap).
Context: --context N raises the ceiling above the checkpoint native 28,723 via
RoPE scaling (yarn/linear). Beyond native, quality is UNVERIFIED — the
checkpoint was never long-context fine-tuned. KV cache costs ~0.17 MB/token
(looped x2 = 112 cache slots); the script estimates memory and warns on OOM risk.

Note: the llama.cpp/GGUF route would need a loop-aware port (like PR #32588
for SenseNova-Loop); until then this runs transformers + peft on MPS.
"""
import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformers import AutoTokenizer, AutoConfig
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


def total_ram_bytes() -> int:
    if platform.system() == "Darwin":
        return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).strip())
    for line in open("/proc/meminfo"):
        if line.startswith("MemTotal"):
            return int(line.split()[1]) * 1024
    return 0


def kv_bytes_per_token(cfg, num_loops: int, dtype_bytes: int) -> int:
    slots = cfg.num_hidden_layers * num_loops
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    return slots * 2 * kv_dim * dtype_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="yulan-team/YuLan-Mini-Instruct")
    ap.add_argument("--hf", default=None, help="HF repo id to auto-download the adapter from")
    ap.add_argument("--ckpt", default=None, help="local adapter dir (adapter/ + loop_gates.pt + loop_config.json)")
    ap.add_argument("--max-new", type=int, default=8192,
                    help="safety cap per response; generation stops at EOS well before this by default")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    ap.add_argument("--prompt", default=None, help="one-shot: generate a single response and exit")
    ap.add_argument("--context", type=int, default=0,
                    help="max context tokens; 0 = checkpoint native (28723). "
                         ">native applies RoPE scaling (quality beyond native is unverified)")
    ap.add_argument("--rope", choices=["yarn", "linear"], default="yarn",
                    help="RoPE scaling type when --context exceeds native")
    ap.add_argument("--repetition-penalty", type=float, default=1.0,
                    help="penalize >1 for already-seen tokens (1.1-1.15 breaks greedy "
                         "loops; 1.0 = off)")
    args = ap.parse_args()

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = pick_dtype(args.dtype, dev)
    dtype_bytes = {torch.bfloat16: 2, torch.float16: 2, torch.float32: 4}[dtype]
    tok = AutoTokenizer.from_pretrained(args.base)

    cfg = AutoConfig.from_pretrained(args.base)
    native_ctx = cfg.max_position_embeddings
    ctx = args.context if args.context > 0 else native_ctx

    # RoPE scaling for contexts beyond native (must be set at load time —
    # rotary embeddings are built from config during init). transformers 5.x
    # keeps RoPE fields in config.rope_parameters — merge, don't replace
    # (replacing drops rope_theta and yarn init gets None).
    extra_cfg = {}
    if args.context > native_ctx:
        factor = args.context / native_ctx
        rope_params = dict(cfg.rope_parameters)
        rope_params["rope_type"] = args.rope
        rope_params["factor"] = factor
        if args.rope == "yarn":
            rope_params["original_max_position_embeddings"] = native_ctx
        extra_cfg = {"rope_parameters": rope_params, "max_position_embeddings": args.context}
        print(f"WARNING: context {args.context} > native {native_ctx}: {args.rope} scaling "
              f"factor {factor:.2f} — quality beyond native is UNVERIFIED "
              f"(checkpoint never long-context fine-tuned)")

    ckpt = Path(args.ckpt) if args.ckpt else (fetch_hf(args.hf) if args.hf else None)
    if ckpt and (ckpt / "loop_config.json").exists():
        lc = json.loads((ckpt / "loop_config.json").read_text())
        m = LoopedLlama.from_pretrained(
            args.base, num_loops=lc["num_loops"], loop_start=lc["loop_start"],
            loop_end=lc["loop_end"], gate_mode=lc.get("gate_mode", "gated"),
            torch_dtype=dtype, **extra_cfg)
        m = PeftModel.from_pretrained(m, str(ckpt / "adapter"))
        if (ckpt / "loop_gates.pt").exists():
            load_gates(m, ckpt / "loop_gates.pt")
        print(f"looped x{lc['num_loops']} [{lc['loop_start']},{lc['loop_end']}) "
              f"{lc.get('gate_mode')} | LoRA r{lc.get('lora_r')} | step {lc.get('step')}")
    else:
        m = LoopedLlama.from_pretrained(args.base, num_loops=1, gate_mode="residual",
                                        torch_dtype=dtype, **extra_cfg)
        print("unlooped base (no adapter)")

    m = m.to(dev).eval()
    gates = {k: [round(x, 4) for x in v.detach().flatten().tolist()]
             for k, v in m.named_parameters() if "loop_gates" in k}
    if gates:
        print("gates:", gates)

    # memory estimate: KV grows with every token of prompt + generation
    base_cfg = m.base.config
    kv_tok = kv_bytes_per_token(base_cfg, m.num_loops, dtype_bytes)
    model_bytes = sum(p.numel() for p in m.parameters()) * dtype_bytes
    worst_kv = (ctx + args.max_new) * kv_tok
    ram = total_ram_bytes()
    budget = ram * (0.65 if platform.system() == "Darwin" else 0.85)
    print(f"context: native {native_ctx}" + (f" -> scaled {ctx} ({args.rope})" if ctx > native_ctx else ""))
    print(f"KV: ~{kv_tok/1e6:.2f} MB/token | worst case ({ctx}+{args.max_new} tok): "
          f"~{worst_kv/1e9:.1f} GB | model ~{model_bytes/1e9:.1f} GB | RAM {ram/1e9:.0f} GB")
    if worst_kv + model_bytes > budget:
        print(f"WARNING: likely OOM at full {ctx}-token context (needs "
              f"~{(worst_kv + model_bytes)/1e9:.0f} GB, budget ~{budget/1e9:.0f} GB). "
              f"Practical ceiling here ~= {int((budget - model_bytes) / kv_tok)} tokens — "
              f"lower --context or shorten prompts.")

    mode = "one-shot" if args.prompt else "chat; '/reset' clears history, Ctrl-D exits"
    print(f"device={dev} dtype={dtype} — {mode} (streams until EOS; Ctrl-C stops generation)\n")

    # Robust stop set: tokenizer EOS + generation_config eos + the chat template's
    # end-of-turn token (<|eot_id|>) — the model ENDS its turn with it, so
    # generation must stop there too. config.eos_token_id alone misses it and the
    # model rambles/repeats after the turn marker.
    stop_ids = set()
    if tok.eos_token_id is not None:
        stop_ids.add(int(tok.eos_token_id))
    gc = getattr(m.base, "generation_config", None)
    gc_eos = getattr(gc, "eos_token_id", None) if gc is not None else None
    if gc_eos is not None:
        for e in (gc_eos if isinstance(gc_eos, (list, tuple, set)) else [gc_eos]):
            stop_ids.add(int(e))
    if "<|eot_id|>" in (tok.chat_template or ""):
        stop_ids.update(tok("<|eot_id|>", add_special_tokens=False)["input_ids"])
    stop_list = sorted(stop_ids)
    print(f"stop ids: {stop_list}")

    def generate_streamed(msgs, on_text=None):
        """Stream tokens as they're generated; Ctrl-C stops generation and keeps
        the partial response. Returns the full decoded text (for history)."""
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
        do_sample = args.temperature > 0
        buffer = []
        prev_text = ""
        try:
            with torch.no_grad():
                for tid in m.generate_stream(ids, max_new_tokens=args.max_new,
                                             do_sample=do_sample,
                                             temperature=max(args.temperature, 1e-5),
                                             eos_token_id=stop_list,
                                             repetition_penalty=args.repetition_penalty):
                    buffer.append(tid)
                    if on_text is not None:
                        # context-aware decode: single-token decode loses spaces
                        # (this tokenizer needs buffer context) — decode the whole
                        # buffer and emit only the new suffix
                        full = tok.decode(buffer, skip_special_tokens=True)
                        if full.startswith(prev_text):
                            on_text(full[len(prev_text):])
                        else:
                            i = 0
                            while i < min(len(prev_text), len(full)) and prev_text[i] == full[i]:
                                i += 1
                            on_text(full[i:])
                        prev_text = full
        except KeyboardInterrupt:
            if on_text is not None:
                on_text("\n[stopped — partial response kept]")
        finally:
            if on_text is not None:
                on_text("\n")
        return tok.decode(buffer, skip_special_tokens=True).strip()

    if args.prompt:
        generate_streamed([{"role": "user", "content": args.prompt}],
                          on_text=lambda s: print(s, end="", flush=True))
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
        print("bot: ", end="", flush=True)
        text = generate_streamed(msgs, on_text=lambda s: print(s, end="", flush=True))
        msgs.append({"role": "assistant", "content": text})
        print(flush=True)


if __name__ == "__main__":
    main()