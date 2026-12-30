"""Looped-transformer wrapper for Llama-family checkpoints (YuLan-Mini et al.).

Executes a configurable range of decoder layers multiple times with shared
weights, in the style of Nanbeige4.2/4.3-3B (``num_loops: 2``, per-loop KV
cache slots) and SenseNova-Loop-9B (physical layers 4..27 run twice).

Two residual modes for the repeated passes:

- ``residual``: hidden states simply flow through each loop pass (Nanbeige
  style). Use for models *trained* with loops, or as the substrate for
  adaptation.
- ``gated``: ``h <- h + g_l * (layer(h) - h)`` with one learnable scalar gate
  per extra loop pass, initialised to 0. At init the model is *exactly* the
  unlooped checkpoint; LoRA + gate training then teaches it to use the loops
  (LoopUno-style gated adaptation). Safe default for a checkpoint that was
  never trained with weight sharing.

KV caching: each (loop pass, layer) pair gets its own cache slot
(``slot = loop_idx * num_hidden_layers + layer_idx``), exactly like
Nanbeige's ``_get_loop_cache_layer_idx``. Every loop pass of the same token
shares one position id / RoPE phase; each slot only ever contains the KVs of
its own pass, so the standard causal mask stays correct.

Targets transformers 5.x (verified on 5.24). Works with any checkpoint whose
model is ``LlamaForCausalLM`` — including YuLan-Mini / YuLan-Mini-Instruct
(56 layers, hidden 1920) re-parameterised onto the Llama architecture.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn as nn

from transformers import LlamaForCausalLM, AutoConfig
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import CausalLMOutputWithPast


@dataclass
class LoopConfig:
    """Looped-transformer settings layered on top of a base checkpoint."""

    num_loops: int = 2                 # total passes over the looped layer range
    loop_start: int = 0                # first physical layer index (inclusive)
    loop_end: Optional[int] = None     # last physical layer index (exclusive); None = all
    gate_mode: str = "gated"           # "gated" | "residual"
    gate_init: float = 0.0             # init value for gated-mode loop gates
    # Experiment knob: Gaussian noise on the final hidden state (training only).
    # "diffusion": per-forward noise level t ~ U(0,1), sigma = noise_sigma * t
    #   (diffusion-style random corruption level); "fixed": constant sigma.
    noise_sigma: float = 0.0
    noise_mode: str = "diffusion"      # "diffusion" | "fixed" | "off"

    def validate(self, num_hidden_layers: int) -> None:
        if self.num_loops < 1:
            raise ValueError("num_loops must be >= 1")
        end = self.loop_end if self.loop_end is not None else num_hidden_layers
        if not (0 <= self.loop_start < end <= num_hidden_layers):
            raise ValueError(
                f"invalid loop range [{self.loop_start}, {end}) for {num_hidden_layers} layers"
            )
        if self.noise_sigma < 0:
            raise ValueError("noise_sigma must be >= 0")
        if self.noise_mode not in ("diffusion", "fixed", "off"):
            raise ValueError(f"noise_mode must be diffusion/fixed/off, got {self.noise_mode!r}")


class LoopedLlama(nn.Module):
    """Weight-shared multi-pass execution of a Llama-family checkpoint."""

    def __init__(
        self,
        base: LlamaForCausalLM,
        num_loops: int = 2,
        loop_start: int = 0,
        loop_end: Optional[int] = None,
        gate_mode: str = "gated",
        gate_init: float = 0.0,
        noise_sigma: float = 0.0,
        noise_mode: str = "diffusion",
    ):
        super().__init__()
        if gate_mode not in ("gated", "residual"):
            raise ValueError(f"gate_mode must be 'gated' or 'residual', got {gate_mode!r}")
        self.base = base
        cfg = base.config
        self.loop_config = LoopConfig(num_loops, loop_start, loop_end, gate_mode, gate_init,
                                      noise_sigma, noise_mode)
        self.loop_config.validate(cfg.num_hidden_layers)
        if self.loop_config.loop_end is None:
            self.loop_config.loop_end = cfg.num_hidden_layers
        self.gate_mode = gate_mode
        n_gates = max(num_loops - 1, 0) if gate_mode == "gated" else 0
        self.loop_gates = nn.Parameter(torch.full((n_gates,), float(gate_init)))
        # convenience mirrors
        self.num_loops = num_loops
        self.loop_start = loop_start
        self.loop_end = loop_end if loop_end is not None else cfg.num_hidden_layers
        # training memory: per-layer gradient checkpointing (off for inference)
        self.gradient_checkpointing = False

    def enable_gradient_checkpointing(self) -> None:
        self.gradient_checkpointing = True

    # ------------------------------------------------------------------ utils
    @property
    def device(self):
        return self.base.device

    def _lm_head_weight(self) -> torch.Tensor:
        if getattr(self.base, "lm_head", None) is not None:
            return self.base.lm_head.weight
        # tied-embedding checkpoints (e.g. YuLan-Mini-Before-Annealing)
        return self.base.model.embed_tokens.weight

    def _resolve_position_ids(self, input_length: int, cache: Optional[DynamicCache]) -> torch.Tensor:
        if cache is not None:
            past = cache.get_seq_length()
        else:
            past = 0
        return torch.arange(input_length, device=self.device).unsqueeze(0) + past

    # ---------------------------------------------------------------- forward
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        cache: Optional[DynamicCache] = None,
        use_cache: bool = False,
        inputs_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        model = self.base.model
        cfg = self.base.config
        L = cfg.num_hidden_layers

        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("provide exactly one of input_ids / inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = model.embed_tokens(input_ids)

        if use_cache and cache is None:
            # pre-allocate one cache slot per (loop pass, layer), Nanbeige-style
            import copy as _copy
            cache_cfg = _copy.copy(cfg)
            cache_cfg.num_hidden_layers = L * self.loop_config.num_loops
            cache = DynamicCache(config=cache_cfg)

        if position_ids is None:
            position_ids = self._resolve_position_ids(inputs_embeds.shape[1], cache)

        causal_mask = create_causal_mask(
            config=cfg,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache=cache,
            position_ids=position_ids,
        )
        position_embeddings = model.rotary_emb(inputs_embeds, position_ids=position_ids)

        hidden = inputs_embeds
        lc = self.loop_config

        def run_layer(li: int, loop_idx: int):
            nonlocal hidden
            layer = model.layers[li]
            # per-(loop, layer) cache slot, Nanbeige-style
            layer.self_attn.layer_idx = loop_idx * L + li

            # gradient checkpointing during training (use_cache is False there,
            # so no cache writes happen inside the checkpointed region)
            if self.gradient_checkpointing and self.training and cache is None:
                from torch.utils.checkpoint import checkpoint as _ckpt
                out = _ckpt(
                    lambda h: layer(
                        h,
                        attention_mask=causal_mask,
                        position_ids=position_ids,
                        position_embeddings=position_embeddings,
                        cache=None,
                        use_cache=False,
                    ),
                    hidden, use_reentrant=False,
                )
            else:
                out = layer(
                    hidden,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                    cache=cache,
                    use_cache=use_cache,
                )
            if lc.gate_mode == "gated" and loop_idx > 0:
                g = self.loop_gates[loop_idx - 1]
                hidden = hidden + g * (out - hidden)
            else:
                hidden = out

        # SenseNova-style order: prefix once, looped block × num_loops, suffix once
        for li in range(0, lc.loop_start):
            run_layer(li, 0)
        for loop_idx in range(lc.num_loops):
            for li in range(lc.loop_start, lc.loop_end):
                run_layer(li, loop_idx)
        for li in range(lc.loop_end, L):
            run_layer(li, 0)

        # Experiment: Gaussian noise on the final hidden state (training only).
        # diffusion-style: per-forward random corruption level t ~ U(0,1).
        if self.training and lc.noise_sigma > 0 and lc.noise_mode != "off":
            if lc.noise_mode == "diffusion":
                t = torch.rand((), device=hidden.device, dtype=hidden.dtype)
                sigma = lc.noise_sigma * t
            else:
                sigma = torch.tensor(float(lc.noise_sigma), device=hidden.device,
                                     dtype=hidden.dtype)
            if float(sigma) > 0:
                hidden = hidden + sigma * torch.randn_like(hidden)

        hidden = model.norm(hidden)
        logits = torch.nn.functional.linear(hidden, self._lm_head_weight())
        return CausalLMOutputWithPast(logits=logits, past_key_values=cache)

    # --------------------------------------------------------------- generate
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.LongTensor,
        max_new_tokens: int = 64,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        eos_token_id: Optional[int] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **gen_kwargs,
    ) -> torch.LongTensor:
        """Minimal generate loop (batch size 1, greedy or sampling)."""
        if input_ids.dim() != 2 or input_ids.shape[0] != 1:
            raise ValueError("generate() currently supports batch size 1 only")
        eos = eos_token_id if eos_token_id is not None else self.base.config.eos_token_id
        if eos is None:
            eos_set = set()
        elif isinstance(eos, (list, tuple, set)):
            eos_set = {int(e) for e in eos}
        else:
            eos_set = {int(eos)}
        generated = input_ids.clone()
        cache: Optional[DynamicCache] = None
        cur_ids = input_ids
        cur_mask = attention_mask

        for _ in range(max_new_tokens):
            out = self.forward(
                input_ids=cur_ids,
                attention_mask=cur_mask,
                cache=cache,
                use_cache=True,
            )
            cache = out.past_key_values
            logits = out.logits[:, -1, :].float()

            if do_sample:
                if temperature <= 0:
                    raise ValueError("temperature must be > 0 when do_sample=True")
                logits = logits / temperature
                if top_k and top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("inf")
                if top_p < 1.0:
                    srt, idx = torch.sort(logits, descending=True)
                    cum = torch.cumsum(torch.softmax(srt, dim=-1), dim=-1)
                    cut = cum > top_p
                    cut[..., 1:] = cut[..., :-1].clone()
                    cut[..., 0] = False
                    srt[cut] = -float("inf")
                    probs = torch.softmax(srt, dim=-1)
                    nxt = torch.multinomial(probs, num_samples=1)
                    nxt_token = idx.gather(1, nxt)
                else:
                    nxt_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
            else:
                nxt_token = logits.argmax(dim=-1, keepdim=True)

            generated = torch.cat([generated, nxt_token], dim=1)
            if eos_set and int(nxt_token.item()) in eos_set:
                break
            cur_ids = nxt_token
            cur_mask = (
                torch.ones(1, generated.shape[1], dtype=torch.long, device=generated.device)
                if cur_mask is None
                else torch.cat([cur_mask, torch.ones(1, 1, dtype=torch.long, device=generated.device)], dim=1)
            )
        return generated

    def generate_stream(
        self,
        input_ids: torch.LongTensor,
        max_new_tokens: int = 64,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: int = 1.0,
        eos_token_id: Optional[int] = None,
        attention_mask: Optional[torch.Tensor] = None,
        repetition_penalty: float = 1.0,
    ):
        """Streaming variant of generate(): yields each new token id as produced.

        Stops (without yielding) at the first EOS token or the cap. Same
        cache/mask/sampling logic as generate(); batch size 1 only. Consumers
        can catch KeyboardInterrupt mid-iteration to stop generation early.
        """
        if input_ids.dim() != 2 or input_ids.shape[0] != 1:
            raise ValueError("generate_stream() currently supports batch size 1 only")
        eos = eos_token_id if eos_token_id is not None else self.base.config.eos_token_id
        if eos is None:
            gc = getattr(self.base, "generation_config", None)
            eos = getattr(gc, "eos_token_id", None) if gc is not None else None
        if eos is None:
            eos_set = set()
        elif isinstance(eos, (list, tuple, set)):
            eos_set = {int(e) for e in eos}
        else:
            eos_set = {int(eos)}
        cache: Optional[DynamicCache] = None
        cur_ids = input_ids
        cur_mask = attention_mask
        seen = input_ids[0].tolist() if repetition_penalty and repetition_penalty != 1.0 else []

        for _ in range(max_new_tokens):
            out = self.forward(
                input_ids=cur_ids,
                attention_mask=cur_mask,
                cache=cache,
                use_cache=True,
            )
            cache = out.past_key_values
            logits = out.logits[:, -1, :].float()
            if seen:
                for prev_id in set(seen):
                    if logits[0, prev_id] > 0:
                        logits[0, prev_id] /= repetition_penalty
                    else:
                        logits[0, prev_id] *= repetition_penalty

            if do_sample:
                if temperature <= 0:
                    raise ValueError("temperature must be > 0 when do_sample=True")
                logits = logits / temperature
                if top_k and top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("inf")
                if top_p < 1.0:
                    srt, idx = torch.sort(logits, descending=True)
                    cum = torch.cumsum(torch.softmax(srt, dim=-1), dim=-1)
                    cut = cum > top_p
                    cut[..., 1:] = cut[..., :-1].clone()
                    cut[..., 0] = False
                    logits[cut] = -float("inf")
                    probs = torch.softmax(logits, dim=-1)
                    nxt = torch.multinomial(probs, num_samples=1)
                    nxt_token = idx.gather(1, nxt)
                else:
                    nxt_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
            else:
                nxt_token = logits.argmax(dim=-1, keepdim=True)

            tid = int(nxt_token.item())
            if eos_set and tid in eos_set:
                break
            seen.append(tid)
            yield tid
            cur_ids = nxt_token
            if cur_mask is None:
                cur_mask = torch.ones(1, input_ids.shape[1] + 1, dtype=torch.long,
                                      device=input_ids.device)
            else:
                cur_mask = torch.cat([cur_mask, torch.ones(1, 1, dtype=torch.long,
                                                           device=input_ids.device)], dim=1)

    # ---------------------------------------------------------- (de)serialize
    def save_loop_config(self, path: Union[str, Path]) -> None:
        Path(path).write_text(json.dumps(asdict(self.loop_config), indent=2))

    @classmethod
    def from_pretrained(
        cls,
        base_id: Union[str, Path],
        num_loops: int = 2,
        loop_start: int = 0,
        loop_end: Optional[int] = None,
        gate_mode: str = "gated",
        gate_init: float = 0.0,
        noise_sigma: float = 0.0,
        noise_mode: str = "diffusion",
        torch_dtype: Optional[torch.dtype] = None,
        loop_config_path: Optional[Union[str, Path]] = None,
        **model_kwargs,
    ) -> "LoopedLlama":
        """Load a base checkpoint (local dir or HF id) and wrap it in loops.

        If ``loop_config_path`` is given it overrides the explicit loop kwargs.
        """
        if loop_config_path is not None:
            lc = LoopConfig(**json.loads(Path(loop_config_path).read_text()))
            num_loops, loop_start, loop_end = lc.num_loops, lc.loop_start, lc.loop_end
            gate_mode, gate_init = lc.gate_mode, lc.gate_init
            noise_sigma, noise_mode = lc.noise_sigma, lc.noise_mode
        if torch_dtype is None:
            torch_dtype = torch.bfloat16
        base = LlamaForCausalLM.from_pretrained(
            str(base_id), torch_dtype=torch_dtype, **model_kwargs
        )
        return cls(base, num_loops, loop_start, loop_end, gate_mode, gate_init,
                   noise_sigma, noise_mode)

    # ------------------------------------------------------------------ misc
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:
        return (
            f"LoopedLlama(loops={self.num_loops}, range=[{self.loop_start},{self.loop_end}), "
            f"mode={self.gate_mode}, params={self.n_params()/1e9:.2f}B)"
        )