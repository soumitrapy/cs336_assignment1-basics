import torch

from cs336_basics.bpe.tokenizer import BPETokenizer
from cs336_basics.models.transformer import softmax

from cs336_basics.config import InferenceConfig, TrainingConfig
from cs336_basics.models.transformer import TransformerLM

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

class Inferencer:
    def __init__(self, config: InferenceConfig):
        self.config = config
        if self.config.device == "cuda":
            assert torch.cuda.is_available(), "CUDA is not available"

        checkpoint = torch.load(self.config.checkpoint_path, weights_only=False, map_location=self.config.device)
        train_config = TrainingConfig(**checkpoint['config'])
        self.model = TransformerLM(vocab_size=train_config.model.vocab_size,
                            context_len=train_config.model.context_len,
                            num_layers=train_config.model.num_layers,
                            d_model=train_config.model.d_model,
                            num_heads=train_config.model.num_heads,
                            d_ff=train_config.model.d_ff,
                            rope_theta=train_config.model.rope_theta,
                            ).to(self.config.device)
        self.model.load_state_dict(checkpoint["model"])

        self.tokenizer = BPETokenizer.from_file(vocab_filepath=self.config.vocab_path,
                                           merges_filepath=self.config.merges_path,
                                           special_tokens=["<|endoftext|>"],
                                           cache_size=2048)

    def generate(self, prompt: str) -> str:
        output = decoding(prompt=prompt,
                          model=self.model,
                          tokenizer=self.tokenizer,
                          tau=self.config.tau,
                          p=self.config.p,
                          max_new_tokens=self.config.max_new_tokens,
                          device=self.config.device)
        return output

               

