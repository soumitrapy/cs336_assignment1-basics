import math
from typing import Optional
from jaxtyping import Float, Int, Bool
from einops import einsum, rearrange

import torch
from torch import Tensor
from torch.nn import Module, Parameter, ModuleList

from cs336_basics.models.basic_blocks import Linear, Embedding


class RMSNorm(Module):
    def __init__(self,
                 d_model: int,
                 eps: float = 1e-5,
                 device: torch.device | None = None,
                 dtype: torch.dtype | None = None
                 ) -> None:
        super().__init__()
        factory_kwargs = {'device': device, 'dtype': dtype}
        self.d_model = d_model
        self.eps = eps
        self.g = Parameter(torch.empty((d_model,), **factory_kwargs))
        self.init_parameters()

    def init_parameters(self) -> None:
        torch.nn.init.ones_(self.g)

    def forward(self,
                x: Float[Tensor,"... d_model"]
                ) -> Float[Tensor,"... d_model"]:
        in_dtype = x.dtype
        x = x.to(torch.float32)
        rms = torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + self.eps)
        y = einsum(x/rms, self.g, "... d_model, d_model -> ... d_model")
        y = y.to(in_dtype)
        return y

class SiLU(Module):
    def forward(self,
                x: Float[Tensor,"... d_model"]
                ) -> Float[Tensor,"... d_model"]:
        return einsum(x, torch.sigmoid(x), "... d_model, ... d_model-> ... d_model")

class SwiGLU(Module):
    def __init__(self,
                 d_model: int,
                 d_ff: int | None = None,
                 ) -> None:
        super().__init__()
        self.d_model = d_model
        if d_ff is None:
            self.d_ff = max(round(d_model/(3*8)), 1)*64 # d_ff = 8/3 * d_model nearest multiple of 64
        else:
            self.d_ff = d_ff
        self.w1 = Linear(self.d_model, self.d_ff)
        self.w3 = Linear(self.d_model, self.d_ff)
        self.w2 = Linear(self.d_ff, self.d_model)
        self.silu = SiLU()

    def forward(self,
                x: Float[Tensor,"... d_model"]
                ) -> Float[Tensor,"... d_model"]:
        x1 = self.silu(self.w1(x))
        x3 = self.w3(x)
        x2 = self.w2(einsum(x1, x3, "... d_ff, ... d_ff -> ... d_ff"))
        return x2       

class ROPE(Module):
    def __init__(self,
                 Theta: float, # Capital Theta
                 d_k: int,
                 max_seq_len: int,
                 device: torch.device | None = None,
                 ) -> None:
        super().__init__()
        if d_k % 2 != 0:
            raise ValueError(f"dim must be even for rotary positional embeddings, got {d_k}")
        self.Theta = Theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        self.device = device
        self.init_parameters()

    def init_parameters(self) -> None:
        theta = 1.0 / (self.Theta ** (torch.arange(0, self.d_k, 2, device=self.device) / self.d_k)) # shape: (dim/2,)
        self.register_buffer("theta", theta, persistent=False)

        # Precompute the sin and cos values for all positions and dimensions
        idx = torch.arange(self.max_seq_len, device=self.theta.device, dtype=self.theta.dtype) # shape: (max_seq_len,)
        idx_theta = einsum(idx, theta, "max_seq_len, half_dim ->  max_seq_len half_dim")
        cache = torch.stack([torch.cos(idx_theta), torch.sin(idx_theta)], dim=-1) # shape: (max_seq_len, dim/2, 2)
        self.register_buffer("cache", cache, persistent=False)
    
    def forward(self,
                x: Float[Tensor,"... seq_len d_k"],
                token_positions: Optional[Int[Tensor,"... seq_len"]] = None,
                ) -> Float[Tensor,"... seq_len d_k"]:

        seq_len = x.shape[-2]
        rope_cache = self.cache[token_positions] if token_positions is not None else self.cache[:seq_len] # shape: (seq_len, dim/2, 2)
        x_half = rearrange(x, '... (h w) -> ... h w', w=2) # shape: (..., seq_len, dim/2, 2)
        x_rotated = torch.stack([x_half[..., 0] * rope_cache[..., 0] - x_half[..., 1] * rope_cache[..., 1],
                                 x_half[..., 0] * rope_cache[..., 1] + x_half[..., 1] * rope_cache[..., 0]], dim=-1) # shape: (..., seq_len, dim/2, 2)
        x_rotated = rearrange(x_rotated, '... h w -> ... (h w)', w=2)
        return x_rotated

def softmax(x: Float[Tensor, "..."],
            dim: int = -1) -> Float[Tensor, "..."]:
    y = x-x.max(dim=dim, keepdim=True).values
    exp = torch.exp(y)
    return exp / torch.sum(exp, dim=dim, keepdim=True)

def scaled_dot_product_attention(q: Float[Tensor, "... query_seq_len d_k"],
                                 k: Float[Tensor, "... key_seq_len d_k"],
                                 v: Float[Tensor, "... key_seq_len d_v"],
                                 mask: Bool[Tensor, "query_seq_len key_seq_len"] = None,
                                 ) -> Float[Tensor, "... query_seq_len d_v"]:

    d_k = q.shape[-1]
    scores =  einsum(q, k, "... query_seq_len d_k, ... key_seq_len d_k -> ... query_seq_len key_seq_len") / (d_k ** 0.5)

    if mask is not None:
        scores = scores.masked_fill(~mask, float('-inf'))
    
    attn_weights = softmax(scores, dim=-1)
    output = einsum(attn_weights, v, "... query_seq_len key_seq_len, ... key_seq_len d_v -> ... query_seq_len d_v")
    return output

class MultiheadSelfAttention(Module):
    def __init__(self, d_model: int, 
                 num_heads: int,
                 theta: float = 10000.0,
                 max_seq_len: int | None = None,
                 ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_v = d_model // num_heads

        self.qkv_proj = Linear(d_model, (self.d_k + self.d_k + self.d_v)*self.num_heads)
        self.out_proj = Linear(self.num_heads * self.d_v, d_model)
        self.rope = None
        if max_seq_len is not None:
            self.rope = ROPE(Theta=theta, d_k=self.d_k, max_seq_len=max_seq_len)

    def forward(self, 
                x: Float[Tensor, "... seq_len d_model"],
                token_positions: Int[Tensor, "... seq_len"] | None = None
                ) -> Float[Tensor, "... seq_len d_model"]:
        proj = self.qkv_proj(x)
        q, k, v = torch.split(proj, [self.num_heads*self.d_k, self.num_heads*self.d_k, self.num_heads*self.d_v], dim=-1) # shape (..., num_heads, seq_len, d_k)
        q = rearrange(q, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads)
        k = rearrange(k, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads)
        v = rearrange(v, "... seq_len (num_heads d_v) -> ... num_heads seq_len d_v", num_heads=self.num_heads)
        if self.rope is not None:
            q, k = self.rope(q, token_positions), self.rope(k, token_positions) # apply rotary positional embeddings
        seq_len = x.shape[-2]
        mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device), diagonal=0) # shape (seq_len, seq_len)
        attn_out = scaled_dot_product_attention(q, k, v, mask) # shape (..., num_heads, seq_len, d_v)
        attn_out = rearrange(attn_out, "... num_heads seq_len d_v -> ... seq_len (num_heads d_v)")
        out = self.out_proj(attn_out)
        return out

class TransformerBlock(Module):
    def __init__(self, 
                 d_model: int, 
                 num_heads: int, 
                 d_ff: int, 
                 theta: float = 10000.0, 
                 max_seq_len: int | None = None,
                 ) -> None:
        super().__init__()
        self.attn = MultiheadSelfAttention(d_model=d_model, num_heads=num_heads, theta=theta, max_seq_len=max_seq_len)
        self.ffn = SwiGLU(d_model=d_model, d_ff=d_ff)
        self.ln1 = RMSNorm(d_model)
        self.ln2 = RMSNorm(d_model)
        
    def forward(self, x: Float[Tensor, "... seq_len d_model"], token_positions: Int[Tensor, "... seq_len"] | None = None) -> Float[Tensor, "... seq_len d_model"]:
        attn_out = self.attn(self.ln1(x), token_positions)
        x = x + attn_out
        ffn_out = self.ffn(self.ln2(x))
        x = x + ffn_out
        return x

class TransformerLM(Module):
    def __init__(self, 
                 vocab_size: int,
                 context_len: int,
                 num_layers: int,
                 d_model: int = 2**13,
                 num_heads: int = 16,
                 d_ff: int = 2**15,
                 rope_theta: float = 10000.0,
                 ) -> None:
        super().__init__()
        self.embedding = Embedding(num_embeddings=vocab_size, embedding_dim=d_model)
        self.num_layers = num_layers
        self.d_model = d_model
        self.layers = ModuleList([TransformerBlock(d_model=d_model, num_heads=num_heads, d_ff=d_ff, theta=rope_theta, max_seq_len=context_len) for _ in range(num_layers)])
        self.final_norm = RMSNorm(d_model)
        self.output_proj = Linear(d_model, vocab_size)

    def forward(self, x: Int[Tensor, "... seq_len"]) -> Float[Tensor, "... seq_len vocab_size"]:
        x = self.embedding(x)                   # shape (..., seq_len, d_model)
        for mha in self.layers:
            x = mha(x, token_positions=None)    # shape (..., seq_len, d_model)
        x = self.final_norm(x)                  # shape (..., seq_len, d_model)
        logits = self.output_proj(x)            # shape (..., seq_len, vocab_size)
        #logits = softmax(logits, dim=-1)
        return logits