# yulan-loop — looped transformer for YuLan-Mini

Makes [YuLan-Mini](https://github.com/RUC-GSAI/YuLan-Mini) (2.42B, Llama-architecture,
56 layers) run as a **looped transformer** — the same idea as
[Nanbeige4.2/4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) (`num_loops: 2`,
22 physical layers executed twice) and
[SenseNova-Loop-9B](https://huggingface.co/sensenova/SenseNova-Loop-9B) (physical
layers 4..27 executed twice, 56 layer-executions per forward).

YuLan-Mini was *not* trained with weight sharing, so the repo ships two ways to use
loops and a training path to adapt the model to them.

## What the wrapper does

`LoopedLlama` wraps any `LlamaForCausalLM` checkpoint and executes:

```
layers [0, loop_start)            once
layers [loop_start, loop_end)     × num_loops   (shared weights)
layers [loop_end, L)              once
```

- **KV cache**: one slot per (loop pass, layer), `slot = loop_idx * L + layer_idx`
  — exactly Nanbeige's `_get_loop_cache_layer_idx`. Every loop pass of the same token
  shares one position id / RoPE phase; each slot only holds its own pass's KVs, so the
  standard causal mask stays correct. Verified: cached decode == full forward (≤3e-7).
- **`residual` mode**: hidden states flow through each pass (Nanbeige style). For models
  trained with loops, or as the substrate for adaptation.
- **`gated` mode**: `h ← h + g·(layer(h) − h)` with one learnable scalar gate per extra
  pass, init 0 → at init the model is *bit-identical* to the unlooped checkpoint.
  LoRA + gate training (LoopUno-style) then teaches it to use the loops. **Recommended
  for YuLan-Mini**, which never saw weight sharing.

## Quick start (inference)

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt

python - <<'EOF'
from transformers import AutoTokenizer
from yulan_loop import LoopedLlama

tok = AutoTokenizer.from_pretrained("yulan-team/YuLan-Mini-Instruct")
# safe path: loops start inactive (gate=0) until adapted
m = LoopedLlama.from_pretrained("yulan-team/YuLan-Mini-Instruct",
                                num_loops=2, loop_start=28, loop_end=56,
                                gate_mode="gated", torch_dtype="auto")
ids = tok("Question: What is the capital of Indonesia?\nAnswer:",
          add_special_tokens=False, return_tensors="pt").input_ids
out = m.generate(ids, max_new_tokens=64, do_sample=False)
print(tok.decode(out[0, ids.shape[1]:]))
EOF
```

Pretrained-with-loops checkpoints (if you adapt one) can use `gate_mode="residual"`.

## Smoke tests

```bash
# tiny random model: equivalence, cache correctness, slot count (seconds, CPU)
python scripts/smoke_test_tiny.py

# real YuLan-Mini-Instruct on CPU bf16: NLL + generations for
# baseline / loop-full×2 / loop-upper×2 / loop-upper×2-gated
python scripts/smoke_test_yulan.py --model /root/models/YuLan-Mini-Instruct
```

Latest CPU results (2026-12-29, bf16, 16-core, 512-token probe, 64-token greedy gens):
see `RESULTS.md` (filled by the smoke run).

## Adapting the model to loops on REASONING data (GPU)

`scripts/train_loop_lora.py` — frozen base (optional 4-bit NF4) + LoRA on the looped
range's projections + trainable loop gates. `--data` options:

```bash
# LFM3 21-source suite (frontier-model reasoning: SmartCode-Fable distill CoT,
# claude-opus reasoning, CoT math/physics/code, codeforces CoT, agentic/code, …):
python scripts/train_loop_lora.py \
    --base yulan-team/YuLan-Mini-Instruct --data lfm3 \
    --loops 2 --loop-start 28 --loop-end 56 --mode gated \
    --lora-r 32 --lora-alpha 64 --4bit --window 4096 \
    --steps 300 --grad-accum 8 --rows-per-source 4000 --out out/yulan-loop-reasoning

# subset of sources:  --data "lfm3:cot_math,codeforces_cots,claude_reasoning"
# small reasoning mix (gsm8k + cot_math + codeforces):  --data reasoning
# explicit caps:  --data "gsm8k,cot_math:2000"
```

Large runs: pre-build data once (tokenisation off the GPU box), like the snl chain:

```bash
python scripts/prepare_data.py --tokenizer /root/models/YuLan-Mini-Instruct \
    --out-dir ./data --suite lfm3 --rows-per-source 4000 --valid-rows 400 --max-len 4096
python scripts/train_loop_lora.py --base ... --data ./data/train.jsonl ...
```

Registries:
- `yulan_loop/lfm3_data.py` — the LFM3 Plateau 22-dataset suite (2 invalid
  `angrygiraffe/` entries replaced by `claude_reasoning` frontier CoT, script-based
  `commitpackft` dropped → 21 sources; all repo ids HF-verified). Assistant-turn-only
  loss masks, multi-turn safe, rendered against the real chat template.
- `yulan_loop/reasoning_data.py` — small focused mix: `gsm8k`, `cot_math`,
  `cot_physics`, `codeforces_cots`, `supra_cot`.

YuLan-Mini-Instruct's chat template has no `` splitting, so CoT stays
ordinary assistant content.

CPU wiring dry-run (no GPU needed):

```bash
python scripts/train_loop_lora.py --base yulan-team/YuLan-Mini-Instruct \
    --data gsm8k:32 --tiny --loops 2 --loop-start 3 --loop-end 6 \
    --steps 3 --window 512 --out /tmp/dry     # random tiny Llama, verifies the whole path
```

Local jsonl also works: `{"text": ...}`, `{"prompt"/"completion"}`, or
`{"messages": [...]}` (with `--chat --assistant-only`).

Output dir: `adapter/` (peft), `loop_gates.pt`, `loop_config.json`. Load for inference:

```python
m = LoopedLlama.from_pretrained(base, num_loops=2, loop_start=28, loop_end=56,
                                gate_mode="gated")
m.load_state_dict(torch.load("out/yulan-loop-lora/loop_gates.pt"), strict=False)  # gates
# + peft PeftModel.from_pretrained(m, "out/yulan-loop-lora/adapter")
```

## YuLan-Mini facts (for reference)

| item | value |
|---|---|
| params | 2.42B (incl. embeddings), vocab 99,000 |
| architecture | Llama: 56 layers, hidden 1920, head_dim 64, 30 Q / 6 KV heads (GQA), SwiGLU 4800 |
| context | 28,723 (rope_theta 490,000) |
| released ckpts | re-parameterised onto plain Llama (`LlamaForCausalLM`); intermediate `yulanmini` ckpts carry WeSaR re-param alphas |
| license | MIT (code + weights) |

Loop-budget options on 56 layers (layer-executions per forward):

| config | exec | note |
|---|---|---|
| baseline | 56 | unlooped |
| loop upper half ×2 (`[28,56)`) | 84 | SenseNova-style, cheapest real loop |
| loop full stack ×2 | 112 | Nanbeige-style, 2× compute |
| loop upper quarter ×3 (`[42,56)`) | 98 | more passes, less range |

## Layout

```
yulan_loop/modeling.py        LoopConfig + LoopedLlama (forward/generate/save)
scripts/smoke_test_tiny.py    correctness suite on a tiny random model
scripts/smoke_test_yulan.py   real-model CPU probe (NLL + generations)
scripts/train_loop_lora.py    LoRA + gate adaptation trainer (GPU)
```

Tested on transformers 5.24.1 / torch 2.16 (CPU). Works with any Llama-family
checkpoint; YuLan-Mini is the primary target.