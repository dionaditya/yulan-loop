"""LoRA + gate adaptation trainer: teach a non-looped checkpoint to use loops.

Recipe (LoopUno-style gated adaptation):
  - base checkpoint frozen (optionally 4-bit NF4)
  - LoRA on the attention/MLP projections inside the looped layer range
  - per-loop residual gates (gated mode, init 0) stay trainable, so at step 0
    the model is *exactly* the unlooped checkpoint and learning opens the loops
  - causal-LM loss; for chat data optionally assistant-only loss

GPU targets: single 24 GB card (RTX 4090 / A5000 class). 4-bit base + LoRA
r=32 on a 2.4 B model fits comfortably at 4k window, batch 1.

Examples
--------
# plain-text fine-tune, loop layers 28..55 twice, gated:
python scripts/train_loop_lora.py --base yulan-team/YuLan-Mini-Instruct \
    --data data.jsonl --loops 2 --loop-start 28 --loop-end 56 --mode gated \
    --4bit --window 4096 --steps 300 --out out/yulan-loop-lora

# chat jsonl ({"messages":[{"role":...,"content":...}]}), assistant-only loss:
python scripts/train_loop_lora.py --base ... --data chat.jsonl --chat \
    --assistant-only ...

Data formats for --data:
  reasoning-source spec (no file path):
    "reasoning"                        default mix: gsm8k + cot_math + codeforces_cots
    "gsm8k,cot_math:2000"              explicit sources, per-source row caps
    (see yulan_loop/reasoning_data.py REASONING_SOURCES for the registry;
     samples get assistant-only loss masks automatically)
  local jsonl file or dir of jsonl:
    {"text": "..."}                     plain continuation, loss on all tokens
    {"messages": [...]}                 chat; needs --chat; last msg = assistant
    {"prompt": "...", "completion": "..."}  loss on completion only
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments  # noqa: F401
from yulan_loop import LoopedLlama
from yulan_loop.reasoning_data import build_reasoning_samples
from yulan_loop.lfm3_data import build_lfm3_samples, ALL_KEYS as LFM3_KEYS


def load_samples(path: Path, tokenizer, args):
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    samples = []
    for f in files:
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "ids" in obj:  # pre-built (prepare_data.py output)
                    ids = obj["ids"]
                    m = obj.get("mask")
                    if isinstance(m, list) and m and isinstance(m[0], (list, tuple)):
                        mask = [0] * len(ids)
                        for s, e in m:
                            for j in range(s, min(e, len(ids))):
                                mask[j] = 1
                    elif isinstance(m, list):
                        mask = list(m)
                    else:
                        mask = [1] * len(ids)
                    samples.append((ids, mask))
                    continue
                if args.chat and "messages" in obj:
                    msgs = obj["messages"]
                    if args.assistant_only and msgs and msgs[-1]["role"] == "assistant":
                        prompt_msgs = msgs[:-1]
                        prompt = tokenizer.apply_chat_template(
                            prompt_msgs, tokenize=False, add_generation_prompt=True
                        )
                        resp = msgs[-1]["content"]
                        full = prompt + resp
                        p_len = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
                        enc = tokenizer(full, add_special_tokens=False, return_tensors=None)
                        mask = [0] * p_len + [1] * (len(enc["input_ids"]) - p_len)
                    else:
                        full = tokenizer.apply_chat_template(msgs, tokenize=False,
                                                             add_generation_prompt=False)
                        enc = tokenizer(full, add_special_tokens=False)
                        mask = [1] * len(enc["input_ids"])
                elif "prompt" in obj:
                    p = obj["prompt"]
                    c = obj.get("completion", "")
                    p_ids = tokenizer(p, add_special_tokens=False)["input_ids"]
                    enc_ids = p_ids + tokenizer(c, add_special_tokens=False)["input_ids"]
                    enc = {"input_ids": enc_ids}
                    mask = [0] * len(p_ids) + [1] * len(enc_ids[len(p_ids):])
                else:
                    enc = tokenizer(obj["text"], add_special_tokens=False)
                    mask = [1] * len(enc["input_ids"])
                samples.append((enc["input_ids"], mask))
    return samples


def collate(samples, window, device, pad_id, min_tokens=0):
    batch_ids, batch_mask = [], []
    for ids, mask in samples:
        # no-truncation policy (snl-loop-lora style): whole samples only.
        # Over-length samples are dropped, never cut — the pre-training filter
        # removes them; this is a safety net for direct jsonl loads.
        if len(ids) > window or len(ids) < max(2, min_tokens):
            continue
        batch_ids.append(torch.tensor(ids, dtype=torch.long))
        batch_mask.append(torch.tensor(mask, dtype=torch.long))
    if not batch_ids:
        return None
    n = max(t.numel() for t in batch_ids)
    in_ids = torch.full((len(batch_ids), n), pad_id, dtype=torch.long)
    attn = torch.zeros((len(batch_ids), n), dtype=torch.long)
    loss_mask = torch.zeros((len(batch_ids), n), dtype=torch.float)
    for i, (t, m) in enumerate(zip(batch_ids, batch_mask)):
        in_ids[i, : t.numel()] = t
        attn[i, : t.numel()] = 1
        loss_mask[i, : m.numel()] = m.float()
    return in_ids.to(device), attn.to(device), loss_mask.to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="base checkpoint: HF id or local dir")
    ap.add_argument("--tokenizer", default=None,
                    help="tokenizer source (default: --base; use a local path in --tiny mode)")
    ap.add_argument("--data", required=True, help="jsonl file or dir of jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--loops", type=int, default=2)
    ap.add_argument("--loop-start", type=int, default=28)
    ap.add_argument("--loop-end", type=int, default=56)
    ap.add_argument("--mode", default="gated", choices=["gated", "residual"])
    ap.add_argument("--noise-sigma", type=float, default=0.0,
                    help="Gaussian noise sigma on the final hidden state (training only)")
    ap.add_argument("--noise-mode", default="diffusion", choices=["diffusion", "fixed", "off"],
                    help="diffusion: per-forward t~U(0,1), sigma=noise_sigma*t; fixed: constant")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--window", type=int, default=4096)
    ap.add_argument("--min-tokens", type=int, default=0,
                    help="drop samples shorter than this (snl-style full-window filtering)")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16"],
                    help="auto: bf16 when supported, fp16 on Volta/V100")
    ap.add_argument("--4bit", dest="four_bit", action="store_true", help="load base in bitsandbytes NF4")
    ap.add_argument("--chat", action="store_true", help="data uses {messages: [...]}")
    ap.add_argument("--assistant-only", action="store_true", help="loss on assistant turn only")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=0,
                    help="intermediate checkpoint (adapter+gates+config) every N steps; 0=only final")
    ap.add_argument("--no-gradient-checkpointing", action="store_true")
    ap.add_argument("--rows-per-source", type=int, default=4000,
                    help="cap per reasoning source when --data is a source spec")
    ap.add_argument("--tiny", action="store_true",
                    help="debug: random-init tiny Llama instead of the real base (CPU wiring dry-run)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("WARNING: no CUDA device — this trainer is meant for GPU runs", file=sys.stderr)

    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if args.dtype == "auto":
        dtype = (torch.float16
                 if device.type == "cuda" and not torch.cuda.is_bf16_supported()
                 else torch.bfloat16)
        if dtype is torch.float16:
            print("note: no native bf16 (Volta/V100) — fp16 throughout")
    else:
        dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16

    model_kwargs = {"torch_dtype": dtype}
    if args.four_bit:
        from transformers import BitsAndBytesConfig
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True,
        )

    print(f"loading base {args.base} ...")
    if args.tiny:
        from transformers import LlamaConfig, LlamaForCausalLM as _LFCL
        tiny_cfg = LlamaConfig(
            vocab_size=tok.vocab_size, hidden_size=128, intermediate_size=256,
            num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=args.window, rope_theta=10000.0,
        )
        wrapped = LoopedLlama(_LFCL(tiny_cfg), num_loops=args.loops,
                              loop_start=min(args.loop_start, 5),
                              loop_end=min(args.loop_end, 6), gate_mode=args.mode,
                              noise_sigma=args.noise_sigma, noise_mode=args.noise_mode)
        print("TINY debug mode: random-init 6-layer Llama — wiring dry-run only")
    else:
        wrapped = LoopedLlama.from_pretrained(args.base, num_loops=args.loops,
                                              loop_start=args.loop_start, loop_end=args.loop_end,
                                              gate_mode=args.mode, noise_sigma=args.noise_sigma,
                                              noise_mode=args.noise_mode, **model_kwargs)
    n_base = wrapped.n_params()

    # LoRA via peft on the looped range's projections
    from peft import LoraConfig, get_peft_model
    looped_names = {f"base.model.layers.{i}" for i in range(args.loop_start, args.loop_end)}
    lora_cfg = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        modules_to_save=None,
    )
    model = get_peft_model(wrapped, lora_cfg)

    # un-freeze the loop gates (peft freezes everything else)
    n_gate_params = 0
    for name, p in model.named_parameters():
        if "loop_gates" in name:
            p.requires_grad_(True)
            n_gate_params += p.numel()

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    print(f"base params: {n_base/1e9:.2f}B | trainable (LoRA r={args.lora_r} + {n_gate_params} gate params): "
          f"{n_train/1e6:.1f}M ({100*n_train/n_base:.2f}%)")
    print(f"loop config: {args.loops} loops over layers [{args.loop_start},{args.loop_end}), mode={args.mode}")
    if not args.no_gradient_checkpointing:
        wrapped.enable_gradient_checkpointing()
        print("gradient checkpointing: ON (per-layer, training only)")

    # data: local jsonl path, pre-built ids+mask jsonl, "lfm3[:key1,key2]"
    # (21-source frontier-reasoning suite), "reasoning" mix, or source spec
    if Path(args.data).exists() or args.data.endswith(".jsonl"):
        samples = load_samples(Path(args.data), tok, args)
    elif args.data.startswith("lfm3"):
        spec = args.data[4:].lstrip(":")
        keys = [k.strip() for k in spec.split(",") if k.strip()] or None
        samples = build_lfm3_samples(tok, keys=keys, rows_per_source=args.rows_per_source,
                                     max_len=args.window, seed=args.seed)
    else:
        spec = "" if args.data == "reasoning" else args.data
        samples = build_reasoning_samples(tok, sources=spec,
                                          rows_per_source=args.rows_per_source,
                                          max_len=args.window)
    print(f"loaded {len(samples)} samples")
    if not samples:
        raise SystemExit("no samples found")
    # no-truncation policy: whole samples only — over-length samples are dropped,
    # never cut (snl-loop-lora style); drop counts are reported per build stage
    n0 = len(samples)
    samples = [(i, m) for i, m in samples if args.min_tokens <= len(i) <= args.window]
    print(f"data policy: whole samples only, no truncation — kept {len(samples)}/{n0} "
          f"(dropped {n0 - len(samples)}: >{args.window} tok or <{args.min_tokens} tok)")
    if not samples:
        raise SystemExit("no samples survive the window/min-tokens policy")
    # host-RAM hardening: numpy int32/int8 instead of Python ints (~7x smaller;
    # 60k samples × 3k tokens as Python lists ≈ 6-7 GB, as numpy ≈ 0.8 GB)
    import numpy as _np
    samples = [(_np.asarray(i, dtype=_np.int32), _np.asarray(m, dtype=_np.int8))
               for i, m in samples]

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / max(10, args.steps * 0.03), 1.0) *
        (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s / args.steps, 1.0))))
    )

    model.train()
    import random
    rng = random.Random(args.seed)
    step = 0
    t_start = time.time()
    run_loss, run_tok = 0.0, 0
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    LOSS_CHUNK = 4096  # fp32 log-softmax kept to one chunk; per-chunk backward

    def save_ckpt(path: Path):
        path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(path / "adapter")
        torch.save({k: v.detach().cpu() for k, v in model.named_parameters()
                    if "loop_gates" in k}, path / "loop_gates.pt")
        (path / "loop_config.json").write_text(json.dumps({
            "base": args.base, "num_loops": args.loops, "loop_start": args.loop_start,
            "loop_end": args.loop_end, "gate_mode": args.mode,
            "lora_r": args.lora_r, "lora_alpha": args.lora_alpha, "step": step,
            "noise_sigma": args.noise_sigma, "noise_mode": args.noise_mode,
        }, indent=2))

    while step < args.steps:
        rng.shuffle(samples)
        opt.zero_grad(set_to_none=True)
        acc_loss, acc_n = 0.0, 0
        for b in range(args.grad_accum):
            batch = samples[(step * args.grad_accum + b) % len(samples)]
            packed = collate([batch], args.window, device, tok.pad_token_id, args.min_tokens)
            if packed is None:
                continue
            in_ids, attn, loss_mask = packed
            try:
                out = model(input_ids=in_ids, attention_mask=attn)
            except torch.cuda.OutOfMemoryError as e:
                peak = (torch.cuda.max_memory_allocated() / 2**30
                        if device.type == "cuda" else 0.0)
                print(f"CUDA OOM at step {step}: window={args.window} "
                      f"sample_len={in_ids.shape[1]} peak_vram={peak:.1f}GiB — "
                      f"lower --window (V100 math-backend attention transient "
                      f"scales ~quadratically)", flush=True)
                raise SystemExit(42) from e
            logits = out.logits  # bf16; fp32 only inside each chunk
            shift_ids = in_ids[:, 1:]
            shift_mask = loss_mask[:, 1:]
            n_tok = shift_mask.sum().clamp(min=1)
            S = shift_ids.shape[1]
            for s0 in range(0, S, LOSS_CHUNK):
                s1 = min(s0 + LOSS_CHUNK, S)
                lp = torch.log_softmax(logits[:, s0:s1, :].float(), dim=-1)
                tok_loss = (-lp.gather(2, shift_ids[:, s0:s1].unsqueeze(-1)).squeeze(-1)
                            * shift_mask[:, s0:s1])
                acc_loss += tok_loss.sum().item()
                (tok_loss.sum() / n_tok / args.grad_accum).backward(retain_graph=(s1 < S))
            acc_n += int(n_tok.item())
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        step += 1
        run_loss += acc_loss
        run_tok += acc_n
        if step % 10 == 0 or step == args.steps:
            el = time.time() - t_start
            vram = (torch.cuda.max_memory_allocated() / 2**30
                    if device.type == "cuda" else 0.0)
            print(f"step {step}/{args.steps}  loss {run_loss/max(run_tok,1):.4f}  "
                  f"({el:.0f}s elapsed, {step/max(el,1e-6)*60:.1f} steps/min"
                  + (f", peak VRAM {vram:.1f}GiB" if vram else "") + ")", flush=True)
            run_loss, run_tok = 0.0, 0
        if args.save_every and step % args.save_every == 0:
            save_ckpt(out_dir / f"ckpt-{step}")
            print(f"  [saved] {out_dir}/ckpt-{step}", flush=True)
        if args.eval_every and step % args.eval_every == 0:
            model.eval()
            ev = samples[: min(8, len(samples))]
            tot, cnt = 0.0, 0
            with torch.no_grad():
                for s in ev:
                    packed = collate([s], args.window, device, tok.pad_token_id)
                    if packed is None:
                        continue
                    in_ids, attn, loss_mask = packed
                    out = model(input_ids=in_ids, attention_mask=attn)
                    lp = torch.log_softmax(out.logits.float(), dim=-1)
                    tl = -lp.gather(2, in_ids[:, 1:].unsqueeze(-1)).squeeze(-1) * loss_mask[:, 1:]
                    tot += tl.sum().item()
                    cnt += int(loss_mask[:, 1:].sum().item())
            print(f"  [eval] loss {tot/max(cnt,1):.4f} on {len(ev)} samples", flush=True)
            model.train()

    # save: LoRA adapter + gates + loop config (base stays referenced, not copied)
    save_ckpt(out_dir)
    print(f"saved adapter + gates + loop config to {out_dir}")


if __name__ == "__main__":
    main()