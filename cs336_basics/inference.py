import torch
from torch import Tensor
from torch.nn import Module

from .bpe_tokenizer import BPETokenizer
from .nn.functional import softmax

def decoding(
        prompt: str,
        model: torch.nn.Module,
        tokenizer: BPETokenizer,
        tau: float = 1.0,
        p: float = 1.0,
        max_new_tokens: int = 100,
        device: str = "cpu",
    ) -> str:
    ids = tokenizer.encode(prompt)
    eof = tokenizer.sp2id["<|endoftext|>"]
    x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0) # (1, seq_len)
    was_training = model.training
    model.eval()
    i = 0
    with torch.inference_mode():
        while i < max_new_tokens:
            logits = model(x) # (1, seq_len, vocab_size)
            logits = logits[:, -1, :] # (1, vocab_size)
            logits = logits / tau
            probs = softmax(logits, dim=-1) # (1, vocab_size)
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            sorted_indices_to_remove = cumulative_probs > p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = False
            indices_to_remove = torch.zeros_like(probs, dtype=torch.bool)
            indices_to_remove.scatter_(dim=-1, index=sorted_indices, src=sorted_indices_to_remove)
            #probs[indices_to_remove] = 0.0
            probs = probs.masked_fill(indices_to_remove, 0.0)
            probs /= probs.sum(dim=-1, keepdim=True)
            next_token_id = torch.multinomial(probs, num_samples=1) # (1,)
            x = torch.cat([x, next_token_id], dim=-1) # (1, seq_len+1)
            i += 1
            if next_token_id.item() == eof:
                break
        
    model.train(was_training)
    output_ids = x.squeeze(0).tolist()
    output_text = tokenizer.decode(output_ids)
    return output_text

               

