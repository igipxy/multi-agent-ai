"""Small, standard decoder-only Transformer with causal attention."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import ModelConfig


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model)
        self.proj = nn.Linear(config.d_model, config.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, steps, width = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = (part.view(batch, steps, self.n_heads, self.head_dim).transpose(1, 2)
                   for part in (q, k, v))
        # PyTorch applies the lower-triangular causal mask inside this operation.
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(attended.transpose(1, 2).contiguous().view(batch, steps, width))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.ffn = nn.Sequential(nn.Linear(config.d_model, config.d_ff), nn.GELU(),
                                 nn.Linear(config.d_ff, config.d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.ffn(self.ln2(x))


class TinyLM(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.context_length, config.d_model)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_layers))
        self.final_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        self.lm_head.weight = self.token_embedding.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(self, tokens: torch.Tensor,
                targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        if tokens.ndim != 2 or tokens.dtype != torch.long:
            raise ValueError("tokens must be an int64 [batch, time] tensor")
        batch, steps = tokens.shape
        if batch < 1 or not 1 <= steps <= self.config.context_length:
            raise ValueError("Input length must be between 1 and context_length")
        if torch.any(tokens < 0) or torch.any(tokens >= self.config.vocab_size):
            raise ValueError("Token ID outside model vocabulary")
        if targets is not None and (targets.shape != tokens.shape or targets.dtype != torch.long):
            raise ValueError("targets must match tokens in shape and int64 dtype")
        positions = torch.arange(steps, device=tokens.device)
        x = self.token_embedding(tokens) + self.position_embedding(positions)[None, :, :]
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.final_norm(x))
        loss = (F.cross_entropy(logits.reshape(-1, self.config.vocab_size), targets.reshape(-1))
                if targets is not None else None)
        return logits, loss

    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, max_new_tokens: int, *, temperature: float = 1.0,
                 top_k: int | None = None, greedy: bool = False,
                 stop_ids: set[int] | None = None) -> torch.Tensor:
        if prompt.ndim != 2 or prompt.shape[0] != 1 or prompt.shape[1] < 1:
            raise ValueError("Generation requires one nonempty [1, time] prompt")
        if prompt.shape[1] > self.config.context_length:
            raise ValueError("Prompt exceeds context_length")
        if max_new_tokens < 0 or temperature <= 0 or (top_k is not None and top_k < 1):
            raise ValueError("Invalid generation limit, temperature, or top_k")
        output = prompt
        for _ in range(max_new_tokens):
            logits, _ = self(output[:, -self.config.context_length:])
            next_logits = logits[:, -1, :] / temperature
            if top_k is not None:
                values, _ = torch.topk(next_logits, min(top_k, next_logits.shape[-1]))
                next_logits = next_logits.masked_fill(next_logits < values[:, -1:], -math.inf)
            next_id = (next_logits.argmax(dim=-1, keepdim=True) if greedy else
                       torch.multinomial(F.softmax(next_logits, dim=-1), 1))
            output = torch.cat((output, next_id), dim=1)
            if stop_ids and int(next_id.item()) in stop_ids:
                break
        return output
