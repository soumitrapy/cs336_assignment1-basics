# Problem (unicode1): Understanding Unicode (1 point)
- a. Null Character ['\x00', as it is non printable character Null]
- b. Printed value is acutally the value of the character which Null or '\x00'. but the representation is actuall the string literal representation of the character itself so it is as ""\\x00'"
- c. It will be a repplace by the non pritable character '\x00'. So the output of "this is a test" + chr(0) + "string" will be: "this is a test\x00string"

# Problem (unicode2): Unicode Encodings (3 points)
- a. UTF-8 is compact (space efficient), ASCII-compatible, widely used in practice.
- b. the decode function decodes each byte individually from each byte string, it will work for ASCII chartacters as these characters only converts into one byte for any Non-ASCII charatters it is transferred into multiple bytes, so for those case individual byte does not represent any valid characters so for any non-ASCII characters we will get error.
- c. any 2-byte with not of the from 110xxxxx 10xxxxxx

# Problem (train_bpe_tinystories): BPE Training on TinyStories (2 points)
- Time: [Total: 243 sec, Pretokenization: 241 sec, Merging: 2.79 sec] num_workers: 4, num_chunks: 24, vocab_size: 10,000 
- longest token: ' accomplishment'

# Problem (train_bpe_expts_owt): BPE Training on OpenWebText (2 points)
- Time: [Total: 1852 sec, Pretokenization: 1260 sec, Merging: 590 sec] num_workers: 4, num_chunks: 100, vocab_size: 32,000
- longest token: 'ÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂÃÂ'

# Problem (tokenizer_experiments): Experiments with tokenizers (4 points)
- a. Average compression ratio for TinyStories tokenizer: 4.14 bytes/token
     Average compression ratio for owt tokenizer: 4.48 bytes/token
- b. Average compression ratio for TinyStories tokenizer on owt data: 3.26 bytes/token. As tinystories tokenizer have not seen more general data set like owt, so the compression will be lower compared to the owt trained tokenizer.
- c. Average throughput for owt tokenizer on owt data: 2259903.50 bytes/second or 2.26 MB/second
To process 852 GB data, it would take 104.72 hours
To process whole owt train data, it would take 1.47 hours
[setup: num_workers = 4, batch_size = 1024, worker_cache_size = 100_000, mp_method = "fork"]
- d.as uint16 can represent total 2^16 unsigned numbers. and my vocab has only 32k id, so it is sufficient for my use case.

# Problem (transformer_accounting): Transformer LM resource accounting (5 points)
| Module | shapes | #parameters | #FLOPS | O(FLOPS) |
|:------ |:------|:------|:------|:------|
| Embedding | ... -> ... d_model | vocab_size.d_model | 0 |
| Rope | ... seq_len d_k -> ... seq_len d_k | 0 | 3.d_k.seq_len |
| Softmax | ... d -> ... d | 0 | 3.d |
| Linear | ... in_features -> ... out_features | out_features.in_features | (2.in_features-1).out_features |
| RMSNorm | ... d_model -> ... d_model | d_model | 3.d_model |
| sigmoid | ... d -> ... d | 0 | 4d |
| SiLU | ... d -> ... d | 0 | 5d |
| SwiGLU | ... d_model -> ... d_model | 3.d_model.d_ff | 6.d_model.d_ff + 6.d_ff |
|scaled_dot_prod_attention (d_k=d_v) | ... seq_len d_k, ... seq_len d_k,  ... seq_len d_k -> ... seq_len d_k | 0 | 4.seq_len<sup>2</sup>.d_k + 3.seq_len<sup>2</sup> | 4.seq_len<sup>2</sup>.d_k |
| MultiheadedAttention (with rope) | ... seq_len d_model -> ... seq_len d_model | 4.d_model.(num_heads.d_k) | **8.seq_len.d_model.(num_heads.d_k)**[qkv_proj+out_proj] + **4.seq_len<sup>2</sup>.(num_heads.d_k)** + 3.seq_len<sup>2</sup>.num_heads [scaled_dot_product] + 6.seq_len.(num_heads.d_k)[rope] [if num_heads.d_k = d_model: 8.seq_len.d_model<sup>2</sup> + 4.seq_len<sup>2</sup>.d_model + 6.seq_len.d_model + 3.seq_len<sup>2</sup>.num_heads |  8.seq_len.d_model.(num_heads.d_k) + 4 seq_len<sup>2</sup>.(num_heads_d_k) [ 8.seq_len.d_model<sup>2</sup> + 4.d_model.seq_len<sup>2</sup>] |
| TransformerBlock| ... seq_len d_model -> ... seq_len d_model | 4_d_model.(num_heads.d_k) + 3.d_model.d_ff + 2.d_model | [MultiheadAttention] + (**6.seq_len.d_model.d_ff** + 6.seq_len.d_ff)[FFN(SwiGLU)] + 2.seq_len.d_model | 8.seq_len.d_model.(num_heads.d_k) + 4 seq_len<sup>2</sup>.(num_heads_d_k) + 4.seq_len.d_ff [ 8.seq_len.d_model<sup>2</sup> + 4.d_model.seq_len<sup>2</sup>] + 4.seq_len.d_ff |
|TransformerLM| ... seq_len -> ... seq_len vocab_size | 2.vocab_size.d_model+d_model+num_layers.(4.d_model.(num_heads.d_k) + 3.d_model.d_ff + 2.d_model) | num_layers.[TransformerBlock]+ 3.seq_len.d_model + 2.seq_len.d_model.vocab_size | num_layers.(8.seq_len.d_model.(num_heads.d_k) + 4 seq_len<sup>2</sup>.(num_heads_d_k) + 4.seq_len.d_ff) + 2.seq_len.vocab_size |

- a. Number of Parameters = 2.vocab_size.d_model + d_model + num_layers.(4_d_model.(num_heads.d_k) + 3.d_model.d_ff + 2.d_model). Total parameters: 1640452800 ~ 1.6B, total parameters in GB (in fp32): 6.5618112 GB
- b.

| Matrix | FLOPS |
|:------ |:------|
| output_proj | 2.seq_len.d_model.vocab_size.(batch) |
|MultiHeadSelfAttention | **8.seq_len.d_model.(num_heads.d_k)**[qkv_proj+out_proj] + **4.seq_len<sup>2</sup>.(num_heads.d_k)** + 3.seq_len<sup>2</sup>.num_heads [scaled_dot_product] + 6.seq_len.(num_heads.d_k)[rope] |
|FFN (SwiGLu) | 6.d_model.d_ff.(batch) |

- c. In most of the cases FFN is taking most of the flops (~60%) followed by multi head attention (~30%)

- d. If I increase the context length, Boottleneck becomes the multihead attention (~73%)

# Problem (learning_rate_tuning): Tuning the learning rate (1 point)
It will depend.

# Problem (adamw_accounting): Resource accounting for training with AdamW (2 points)
Memory usage of Activation means the memory occupied by the intermediate values produced during the forward pass that need to be kept for the backward pass.

```
batch_size: B
context_length: T
vocab_size: V
d_model: d
d_ff: (8/3)d
num_heads: h
num_layers: L

TransformerLM: L(8BTd + 4BTd_ff + 2BhT^2) + BTd + 2BTV = L((18.67)BTd + 2BhT^2)+ BTd + 2BTV
    TransformerBlock: 8BTd + 4BTd_ff + 2BhT^2 = (18.67)BTd + 2BhT^2
        RMSNorm(s): 2BTd
        MultiHeadAttention: 5BTd + 2BhT^2
            𝑄𝐾𝑉 projections: 3BTd
            𝑄𝐾⊤ matrix multiply: BhT^2
            softmax: BhT^2
            weighted sum of values: BTd
            output projection: BTd

        FFN(SwiGLU): 4BTd_ff + BTd = (11.67)BTd
            𝑊1: BT.d_ff
            𝑊2: BT.d_ff
            SiLU on the gate branch: BT.d_ff
            element-wise product: BT.d_ff
            𝑊3: BTd

    Final RMSNorm: BTd
    Output Embedding: BTV
    CrossEntropy on logits: BTV
```
- a.


|Component|#Float32|
|:-----|:-----|
| Parameters | 2Vd + d + L(4d^2+3d.d_ff + 2d) |
| Gradients | #Parameters |
| Optimizer State | 2#Parameters |
| Activations | BTd + 2BTV + L(8BTd + 4BTd_ff + 2BhT^2) |

- b. GPT2-XL Config: vocab_size:  50,257
context_length:  1,024
num_layers:  48
d_model:  1,600
num_heads:  25
d_ff:  4,288 (the nearest multiple of 64 to 8/3 × 1600)

- c. #FLOPs= 12 #Parameters

- d.

