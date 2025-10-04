
"""Minimal decoder-only Transformer implementation using NumPy."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

Array = np.ndarray


def softmax(x: Array, axis: int = -1) -> Array:
    """Numerically stable softmax."""
    x_max = np.max(x, axis=axis, keepdims=True)
    exps = np.exp(x - x_max)
    return exps / np.sum(exps, axis=axis, keepdims=True)


def gelu(x: Array) -> Array:
    """Gaussian Error Linear Unit used in GPT-style models."""
    coeff = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + np.tanh(coeff * (x + 0.044715 * np.power(x, 3))))


def causal_mask(seq_len: int, dtype=np.float32) -> Array:
    """Upper-triangular causal attention mask with large negative values."""
    mask = np.triu(np.ones((seq_len, seq_len), dtype=dtype), k=1)
    return np.where(mask == 1, -1e9, 0.0).reshape(1, 1, seq_len, seq_len)


@dataclass
class TransformerConfig:
    vocab_size: int
    max_seq_len: int
    d_model: int = 128
    num_heads: int = 4
    num_layers: int = 4
    d_ff: int = 512
    eps: float = 1e-5
    positional_encoding: str = "sinusoidal"
    rope_theta: float = 10000.0
    tie_weights: bool = False
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        if self.d_model % self.num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        if self.positional_encoding not in {"sinusoidal", "learned", "rope"}:
            raise ValueError("Unsupported positional encoding option")


class TokenEmbedding:
    """Token lookup embedding."""

    def __init__(self, vocab_size: int, d_model: int, rng: np.random.Generator) -> None:
        limit = 1 / math.sqrt(d_model)
        self.weight = rng.uniform(-limit, limit, size=(vocab_size, d_model)).astype(np.float32)

    def __call__(self, tokens: Array) -> Array:
        return self.weight[tokens]


class SinusoidalPositionalEncoding:
    """Deterministic sinusoidal positional encodings (Vaswani et al., 2017)."""

    def __init__(self, d_model: int, max_len: int) -> None:
        self.d_model = d_model
        self.max_len = max_len
        self.table = self._build_table(max_len, d_model)

    @staticmethod
    def _build_table(max_len: int, d_model: int) -> Array:
        positions = np.arange(max_len)[:, None]
        div_term = np.exp(np.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        table = np.zeros((max_len, d_model), dtype=np.float32)
        table[:, 0::2] = np.sin(positions * div_term)
        table[:, 1::2] = np.cos(positions * div_term)
        return table

    def __call__(self, seq_len: int) -> Array:
        if seq_len > self.max_len:
            self.table = self._build_table(seq_len, self.d_model)
            self.max_len = seq_len
        return self.table[:seq_len]


class LearnedPositionalEncoding:
    """Trainable positional embeddings."""

    def __init__(self, d_model: int, max_len: int, rng: np.random.Generator) -> None:
        limit = 1 / math.sqrt(d_model)
        self.weight = rng.uniform(-limit, limit, size=(max_len, d_model)).astype(np.float32)

    def __call__(self, seq_len: int) -> Array:
        if seq_len > self.weight.shape[0]:
            raise ValueError("Sequence length exceeds learned positional table")
        return self.weight[:seq_len]


class RotaryPositionalEmbedding:
    """Rotary positional embedding cache for RoPE (Su et al., 2021)."""

    def __init__(self, dim: int, max_seq_len: int, base: float = 10000.0) -> None:
        if dim % 2 != 0:
            raise ValueError("Head dimension must be even for rotary embeddings")
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        self.cos, self.sin = self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> Tuple[Array, Array]:
        positions = np.arange(seq_len)[:, None]
        inv_freq = 1.0 / (self.base ** (np.arange(0, self.dim, 2) / self.dim))
        angles = positions * inv_freq
        cos = np.cos(angles).astype(np.float32)
        sin = np.sin(angles).astype(np.float32)
        return cos, sin

    def get_cos_sin(self, seq_len: int) -> Tuple[Array, Array]:
        if seq_len > self.max_seq_len:
            self.max_seq_len = seq_len
            self.cos, self.sin = self._build_cache(seq_len)
        return self.cos[:seq_len], self.sin[:seq_len]


def apply_rotary_pos_emb(x: Array, cos: Array, sin: Array) -> Array:
    """Applies rotary positional embeddings to query/key tensors."""
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    x_even = x[..., ::2]
    x_odd = x[..., 1::2]
    x[..., ::2] = x_even * cos - x_odd * sin
    x[..., 1::2] = x_odd * cos + x_even * sin
    return x


class LayerNorm:
    """Layer normalization with learnable affine parameters."""

    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        self.gamma = np.ones((d_model,), dtype=np.float32)
        self.beta = np.zeros((d_model,), dtype=np.float32)
        self.eps = eps

    def __call__(self, x: Array) -> Array:
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
        normed = (x - mean) / np.sqrt(var + self.eps)
        return self.gamma * normed + self.beta


class Linear:
    """Affine transformation: y = x @ W + b."""

    def __init__(self, in_features: int, out_features: int, rng: np.random.Generator) -> None:
        limit = 1 / math.sqrt(in_features)
        self.weight = rng.uniform(-limit, limit, size=(in_features, out_features)).astype(np.float32)
        self.bias = np.zeros((out_features,), dtype=np.float32)

    def __call__(self, x: Array) -> Array:
        return x @ self.weight + self.bias


class MultiHeadAttention:
    """Multi-head self-attention with optional rotary embeddings."""

    def __init__(self, config: TransformerConfig, rng: np.random.Generator) -> None:
        d_model = config.d_model
        num_heads = config.num_heads
        head_dim = d_model // num_heads

        self.num_heads = num_heads
        self.head_dim = head_dim
        self.use_rope = config.positional_encoding == "rope"
        self.rotary = RotaryPositionalEmbedding(head_dim, config.max_seq_len, config.rope_theta) if self.use_rope else None

        self.q_proj = Linear(d_model, d_model, rng)
        self.k_proj = Linear(d_model, d_model, rng)
        self.v_proj = Linear(d_model, d_model, rng)
        self.out_proj = Linear(d_model, d_model, rng)

    def _reshape_to_heads(self, x: Array) -> Array:
        batch, seq_len, _ = x.shape
        x = x.reshape(batch, seq_len, self.num_heads, self.head_dim)
        return np.transpose(x, (0, 2, 1, 3))

    def _reshape_from_heads(self, x: Array) -> Array:
        batch, heads, seq_len, head_dim = x.shape
        x = np.transpose(x, (0, 2, 1, 3)).reshape(batch, seq_len, heads * head_dim)
        return x

    def __call__(self, x: Array, mask: Optional[Array] = None) -> Tuple[Array, Array]:
        q = self._reshape_to_heads(self.q_proj(x))
        k = self._reshape_to_heads(self.k_proj(x))
        v = self._reshape_to_heads(self.v_proj(x))

        if self.use_rope:
            seq_len = q.shape[2]
            cos, sin = self.rotary.get_cos_sin(seq_len)
            q = apply_rotary_pos_emb(q, cos, sin)
            k = apply_rotary_pos_emb(k, cos, sin)

        dk = self.head_dim
        scores = (q @ np.transpose(k, (0, 1, 3, 2))) / math.sqrt(dk)
        if mask is not None:
            scores = scores + mask
        weights = softmax(scores, axis=-1)
        attended = weights @ v
        combined = self._reshape_from_heads(attended)
        output = self.out_proj(combined)
        return output, weights


class FeedForward:
    """Position-wise feed-forward network."""

    def __init__(self, config: TransformerConfig, rng: np.random.Generator) -> None:
        self.fc1 = Linear(config.d_model, config.d_ff, rng)
        self.fc2 = Linear(config.d_ff, config.d_model, rng)

    def __call__(self, x: Array) -> Array:
        return self.fc2(gelu(self.fc1(x)))


class TransformerBlock:
    """Pre-norm transformer block with residual connections."""

    def __init__(self, config: TransformerConfig, rng: np.random.Generator) -> None:
        self.ln1 = LayerNorm(config.d_model, config.eps)
        self.self_attn = MultiHeadAttention(config, rng)
        self.ln2 = LayerNorm(config.d_model, config.eps)
        self.ffn = FeedForward(config, rng)

    def __call__(self, x: Array, mask: Optional[Array]) -> Tuple[Array, Dict[str, Array]]:
        attn_input = self.ln1(x)
        attn_output, weights = self.self_attn(attn_input, mask)
        x = x + attn_output
        ffn_input = self.ln2(x)
        ffn_output = self.ffn(ffn_input)
        x = x + ffn_output
        diagnostics = {
            "attn_weights": weights,
            "attn_input": attn_input,
            "ffn_input": ffn_input,
        }
        return x, diagnostics


class SimpleTokenizer:
    """Character-level tokenizer for demonstration purposes."""

    def __init__(self, alphabet: str) -> None:
        if len(set(alphabet)) != len(alphabet):
            raise ValueError("Alphabet must not contain duplicate characters")
        self.alphabet = alphabet
        self.pad_token = "<PAD>"
        self.tokens = [self.pad_token] + list(alphabet)
        self.stoi = {ch: idx + 1 for idx, ch in enumerate(alphabet)}
        self.stoi[self.pad_token] = 0
        self.itos = {idx: ch for ch, idx in self.stoi.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def encode(self, text: str, max_len: int) -> np.ndarray:
        ids = [self.stoi.get(ch, 0) for ch in text]
        if len(ids) > max_len:
            raise ValueError("Input sequence longer than model max length")
        padded = ids + [0] * (max_len - len(ids))
        return np.array([padded], dtype=np.int64)

    def decode(self, ids) -> str:
        chars = []
        for idx in ids:
            if idx == 0:
                continue
            chars.append(self.itos.get(int(idx), ""))
        return "".join(chars)


class GPTDecoder:
    """Decoder-only Transformer (GPT-style) forward pass."""

    def __init__(self, config: TransformerConfig) -> None:
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.token_embed = TokenEmbedding(config.vocab_size, config.d_model, self.rng)
        self.use_rope = config.positional_encoding == "rope"
        if self.use_rope:
            self.pos_embed = None
        elif config.positional_encoding == "learned":
            self.pos_embed = LearnedPositionalEncoding(config.d_model, config.max_seq_len, self.rng)
        else:
            self.pos_embed = SinusoidalPositionalEncoding(config.d_model, config.max_seq_len)
        self.blocks = [TransformerBlock(config, self.rng) for _ in range(config.num_layers)]
        self.final_ln = LayerNorm(config.d_model, config.eps)
        self.output_proj = Linear(config.d_model, config.vocab_size, self.rng)
        if self.config.tie_weights:
            self.output_proj.weight = self.token_embed.weight.T

    def forward(self, tokens: Array, return_attn: bool = False) -> Tuple[Array, Array, Optional[List[Array]]]:
        if tokens.ndim != 2:
            raise ValueError("tokens must have shape (batch, seq_len)")
        _, seq_len = tokens.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError("Sequence length exceeds configured maximum")

        x = self.token_embed(tokens) * math.sqrt(self.config.d_model)
        if not self.use_rope and self.pos_embed is not None:
            positions = self.pos_embed(seq_len)
            x = x + positions[None, :, :]

        mask = causal_mask(seq_len, dtype=x.dtype)

        attn_records: List[Array] = []
        for block in self.blocks:
            x, block_info = block(x, mask)
            if return_attn:
                attn_records.append(block_info["attn_weights"])

        x = self.final_ln(x)
        logits = self.output_proj(x)
        probs = softmax(logits[:, -1, :], axis=-1)
        if return_attn:
            return logits, probs, attn_records
        return logits, probs, None

    def next_token(self, tokens: Array) -> int:
        """Returns the most likely next token id for the final position."""
        _, probs, _ = self.forward(tokens)
        return int(np.argmax(probs, axis=-1)[0])

    def next_token_distribution(self, text: str, tokenizer: SimpleTokenizer, top_k: int | None = None) -> List[Tuple[str, float]]:
        """Returns sorted list of next-character probabilities for a given input string."""
        if not text:
            raise ValueError("Input text must be non-empty")
        seq_len = len(text)
        if seq_len > self.config.max_seq_len:
            raise ValueError("Input text longer than configured max_seq_len")
        tokens = tokenizer.encode(text, seq_len)
        _, probs, _ = self.forward(tokens)
        distribution = probs[0]
        char_probs: List[Tuple[str, float]] = []
        pad_idx = tokenizer.stoi[tokenizer.pad_token]
        for idx, prob in enumerate(distribution):
            if idx == pad_idx:
                continue
            char = tokenizer.itos.get(idx, "")
            if char:
                char_probs.append((char, float(prob)))
        char_probs.sort(key=lambda item: item[1], reverse=True)
        if top_k is not None:
            char_probs = char_probs[:top_k]
        return char_probs
