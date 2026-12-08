import math
from einops import einsum
from jaxtyping import Float, Int

import torch
from torch import Tensor
from torch.nn import Module, Parameter
from torch.nn.init import trunc_normal_


class Linear(Module):
    def __init__(self,
                 in_features: int,
                 out_features: int,
                 device: torch.device | None = None,
                 dtype: torch.dtype | None = None
                 ) -> None:
        super().__init__()
        factory_kwargs = {'device': device, 'dtype': dtype}
        self.in_features = in_features
        self.out_features = out_features
        self.w = Parameter(torch.empty((out_features, in_features), **factory_kwargs))
        self.init_parameters()

    def init_parameters(self) -> None:
        trunc_normal_(self.w, mean=0.0, std=math.sqrt(2/(self.in_features + self.out_features)))
        
    def forward(self,
                x: Float[Tensor,"... in_features"]
                ) -> Float[Tensor,"... out_features"]:
        y = einsum(x, self.w, "... in_features, out_features in_features -> ... out_features")
        return y

class Embedding(Module):
    def __init__(self,
                 num_embeddings: int,
                 embedding_dim: int,
                 device: torch.device | None = None,
                 dtype: torch.dtype | None = None
                 ) -> None:
        super().__init__()
        factory_kwargs = {'device': device, 'dtype': dtype}
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.w = Parameter(torch.empty((num_embeddings, embedding_dim), **factory_kwargs))
        self.init_parameters()

    def init_parameters(self) -> None:
        trunc_normal_(self.w, mean=0.0, std=1.0)

    def forward(self,
                token_ids: Int[Tensor,"..."]
                ) -> Float[Tensor,"... embedding_dim"]:
        y = self.w[token_ids]
        return y