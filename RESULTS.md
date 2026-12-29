# YuLan-Mini looped smoke results — CPU probe, 2026-12-29

Setup: YuLan-Mini-Instruct (2.42B, bf16), 16-core CPU, 512-token probe text
(encyclopedia + code + math mix, 451 tok after tokenize), greedy generations,
transformers 5.24.1. Per-token NLL → perplexity.

| config | layer-exec/forward | probe ppl | time |
|---|---|---|---|
| baseline (unlooped) | 56 | **5.45** | 145s |
| loop-full ×2 (residual) | 112 | 23.76 | 301s |
| loop-upper [28,56) ×2 (residual) | 84 | 10.19 | 531s |
| loop-upper ×2, gated g=0 | 84 | **5.45** | 461s |

## Reading

1. **Raw weight-sharing hurts.** Re-running layers the model never trained with
   loops degrades perplexity 1.9× (upper half) to 4.4× (full stack). This is the
   "looped is not useful" evidence — expected for a checkpoint with no loop training.
2. **Gated mode at g=0 is exactly the baseline** (identical ppl, and identical
   greedy generations) — the loops start switched off, so adaptation training has
   a safe starting point (no degradation risk at step 0).
3. **Conclusion:** loops only pay off after gated LoRA adaptation
   (`train_loop_lora.py --data reasoning --mode gated`). Gates should move from 0
   during training; success = gsm8k-test accuracy ≥ baseline with loops open.

## Note on generations

With raw "Question: …\nAnswer:" prompts (no chat template), the *baseline* model
already emits structured deliberation ("Step 1: Understand the question…") on the
capital-of-Indonesia prompt — latent step-by-step ability exists; the reasoning
adapter's job is to make it reliable and to make the loops earn their compute.