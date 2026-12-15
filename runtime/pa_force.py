"""Forced decoding for decode-path teacher forcing (scripts/swe_tf.py --score), Model Runner V2 interface (vLLM 0.31).

A request with vllm_xargs {"pa_force": [token ids], "pa_force_plen": prompt length} has the token it samples at
position p forced to pa_force[p - prompt length]: every other logit of that row is set to -inf. The V2 sampler copies
the logits to a new FP32 tensor before any logits processor runs and computes the returned logprobs (logprobs_mode
raw_logprobs, the default) from the unmodified copy, so they are the model's own next-token distribution at each
forced position. Server flag: --logits-processors pa_force:ForceTokens (this file on sys.path via the pa_noise .pth).
Import-light: the frontend imports this class only to validate params.
"""
from __future__ import annotations

from vllm.v1.worker.gpu.sample.logits_processor import LogitsProcessor

MAXF = 4096                                             # longest forced continuation


class ForceTokens(LogitsProcessor):
    def __init__(self, vllm_config, req_states):
        import torch
        self.dev = req_states.device
        n = req_states.max_num_reqs
        self.fbuf = torch.zeros((n, MAXF), dtype=torch.long, device=self.dev)
        self.flen = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.plen = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.staged = {}
        self.active = set()

    @classmethod
    def validate_params(cls, sampling_params) -> None:
        x = sampling_params.extra_args or {}
        f = x.get("pa_force")
        if f is None:
            return
        if not isinstance(f, list) or not f or len(f) > MAXF or not all(isinstance(t, int) and t >= 0 for t in f):
            raise ValueError(f"pa_force must be a non-empty list of at most {MAXF} token ids")
        if not isinstance(x.get("pa_force_plen"), int) or x["pa_force_plen"] <= 0:
            raise ValueError("pa_force needs pa_force_plen (the prompt length in tokens)")

    def add_request(self, req_idx: int, sampling_params) -> bool:
        x = sampling_params.extra_args or {}
        f = x.get("pa_force")
        if f:
            self.staged[req_idx] = (list(f), int(x["pa_force_plen"]))
            self.active.add(req_idx)
            return True
        self.staged[req_idx] = None
        self.active.discard(req_idx)
        return False

    def apply_staged_writes(self) -> None:
        if not self.staged:
            return
        import torch
        for i, v in self.staged.items():
            if v is None:
                self.flen[i] = 0
                continue
            f, plen = v
            self.fbuf[i, :len(f)] = torch.tensor(f, dtype=torch.long, device=self.dev)
            self.flen[i] = len(f)
            self.plen[i] = plen
        self.staged.clear()

    def apply(self, logits, ctx):
        if not self.active:
            return logits
        import torch
        slots = ctx.expanded_idx_mapping.long()
        k = ctx.pos.long() + 1 - self.plen[slots]          # index of the token sampled at this row
        fl = self.flen[slots]
        ok = (fl > 0) & (k >= 0) & (k < fl)
        tok = self.fbuf[slots, k.clamp(0, MAXF - 1)]
        rows = torch.arange(logits.shape[0], device=logits.device)
        keep = logits[rows, tok]
        logits.masked_fill_(ok[:, None], float("-inf"))
        logits[rows, tok] = torch.where(ok, torch.zeros_like(keep), keep)
        return logits
