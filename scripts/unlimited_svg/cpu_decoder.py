# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""A CPU stand-in for the chip decoder: the pure-torch `mirror.py` behind the same four calls the server makes on `UnlimitedSVGPort`
(`reset`, `prefill`, `decode`, `max_len`). It lets the whole server (encoder, request validator, greedy loop, streaming) run on real weights with no chip.
It is slow (the expert loop runs on the host) and is used only by `check_server.py`; it is not shipped in the bundle.
"""
import mirror
import torch


class CpuDecoder:
    def __init__(self, weights_path: str, max_len: int = 8192, dtype=torch.bfloat16):
        self.W = mirror.load_weights(weights_path, dtype)
        self.dtype, self.max_len, self.m, self.pos = dtype, max_len, None, 0

    def reset(self):
        self.m, self.pos = mirror.Mirror(self.W, self.dtype, "loop"), 0

    @torch.inference_mode()
    def prefill(self, embeds: torch.Tensor) -> torch.Tensor:
        if embeds.shape[0] > self.max_len:
            raise ValueError("prompt does not fit max_len")
        h = self.m.forward(embeds.to(self.dtype), 0)
        self.pos = embeds.shape[0]
        return self.m.logits(h)

    @torch.inference_mode()
    def decode(self, token: int) -> torch.Tensor:
        if self.pos >= self.max_len:
            raise ValueError("KV cache is full")
        h = self.m.forward(self.W["model.embed_tokens.weight"][token].unsqueeze(0), self.pos)
        self.pos += 1
        return self.m.logits(h)
