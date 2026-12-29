"""CPU smoke test for LoopedLlama on a tiny random Llama config.

Checks:
  1. gated mode with gate=0 reproduces the unlooped base model exactly
  2. gated mode with gate=1 equals residual-mode sequential execution
  3. cached generation matches a single full forward (both modes)
  4. cache holds num_loops * num_hidden_layers slots
  5. loops with gate!=0 actually change the output (sanity)
"""
import sys, torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from transformers import LlamaConfig, LlamaForCausalLM
from yulan_loop import LoopedLlama

torch.manual_seed(0)

cfg = LlamaConfig(
    vocab_size=512, hidden_size=96, intermediate_size=192,
    num_hidden_layers=6, num_attention_heads=6, num_key_value_heads=2,
    max_position_embeddings=512, rope_theta=10000.0,
)
base = LlamaForCausalLM(cfg).eval()
torch.manual_seed(1)
ids = torch.randint(0, 512, (1, 16))

# --- 1. gate=0 => identical to base -----------------------------------------
looped = LoopedLlama(base, num_loops=3, loop_start=1, loop_end=4, gate_mode="gated", gate_init=0.0).eval()
with torch.no_grad():
    a = base(input_ids=ids).logits
    b = looped(input_ids=ids).logits
d1 = (a - b).abs().max().item()
print(f"[1] gate=0 vs base        max|diff| = {d1:.2e}")
assert d1 < 1e-5, "gate=0 must reproduce the base model"

# --- 2. gate=1 gated == residual sequential ---------------------------------
g1 = LoopedLlama(base, num_loops=3, loop_start=1, loop_end=4, gate_mode="gated", gate_init=1.0).eval()
r1 = LoopedLlama(base, num_loops=3, loop_start=1, loop_end=4, gate_mode="residual").eval()
with torch.no_grad():
    bg = g1(input_ids=ids).logits
    br = r1(input_ids=ids).logits
d2 = (bg - br).abs().max().item()
print(f"[2] gated(g=1) vs residual max|diff| = {d2:.2e}")
assert d2 < 1e-5

# --- 3. cached generation == full forward ------------------------------------
for name, model in [("gated", g1), ("residual", r1)]:
    with torch.no_grad():
        gen = model.generate(ids, max_new_tokens=6, do_sample=False)
        assert gen.shape == (1, 22), gen.shape
        whole = model(input_ids=gen).logits  # single no-cache pass over everything

        # incremental (cached) path: prefill once, then feed only the new token
        inc = None
        cache = None
        cur = ids
        d3_last = 0.0
        for t in range(6):
            out = model(input_ids=cur, cache=cache, use_cache=True)
            cache = out.past_key_values
            inc = out.logits[:, -1, :]
            d3_last = max(d3_last, (inc - whole[:, ids.shape[1] - 1 + t, :]).abs().max().item())
            cur = inc.argmax(-1, keepdim=True)  # only the new token from now on
        print(f"[3] {name}: cached-vs-full max|diff| over 6 steps = {d3_last:.2e}")
        assert d3_last < 1e-4

# --- 4. cache slot count ------------------------------------------------------
m = LoopedLlama(base, num_loops=3, loop_start=1, loop_end=4, gate_mode="residual").eval()
with torch.no_grad():
    out = m(input_ids=ids, use_cache=True)
n_slots = len(out.past_key_values.layers)
print(f"[4] cache slots = {n_slots} (expect 3*6 = 18)")
assert n_slots == 18

# --- 5. loops change behaviour when gate != 0 ---------------------------------
m2 = LoopedLlama(base, num_loops=2, loop_start=0, loop_end=6, gate_mode="gated", gate_init=0.5).eval()
with torch.no_grad():
    c = m2(input_ids=ids).logits
d5 = (a - c).abs().max().item()
print(f"[5] looped(g=0.5) vs base max|diff| = {d5:.3f} (must be > 0)")
assert d5 > 1e-3

print("\nALL SMOKE TESTS PASSED")