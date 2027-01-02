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
- $B$ : batch_size
- $L$ : seq_len
- $V$ : vocab_size
- $d$ : d_model
- $n$ : num_layers
- $d_q=d_k=d_v$ : q, k, v dimensions
- $H$ : num_heads ($H.d_q=d$)
- $d_{ff}$ : dimention of feed-forward layer
- $n$ : num of MultiheadedAttention Layers




| Module | shapes | parameters | FLOPS | O(FLOPS) |
|:------ |:------|:------|:------|:------:|
| TransformerLM | $B, L => B, L, V$ | $2Vd+d+n(4d^2+3dd_{ff}+2d)$ | $BL(4d+2Vd)+$ n(TransformerBlock) | $BLd^2+BdL^2+BLdd_{ff}+BLVd$ |
| TransformerBlock | $B,L,d => B,L,d$ | $4d^2+3dd_{ff}+2d$ | $4BLd^2+6BHLd+4BdL^2+3BHL^2+6BLdd_{ff} + 6BLd_{ff}+ 10BLd $| $BLd^2+BdL^2+BLdd_{ff}$ |
| Embedding | $B, L => B, L, d$ | $Vd$ | 0 | 0 |
| RMSNorm | $B,L,d => B,L,d$ | $d$ | $BL(4d+2)$ | $BLd$ |
| Linear | $B,L,d => B,L,V$ | $Vd$ | $2BLVd$ | $BLVd$ |
| MultiHeadedAttention | $B,L,d => B,L,d$ | $4Hd_qd = 4d^2$ | $2BLd3Hd_q+6BHLd_q+4BL^2d+3BHL^2+2BLd^2=8BLd^2+6BHLd+4BdL^2+3BHL^2$ | $BLd^2+BdL^2$ |
| scaled_dot_product | $B,H,L,d_q => B,H,L,d_q$ | $0$ | $4BHL^2d_k+3BHL^2=4BL^2d+3BL^2H$ | $BL^2d$ |
| Softmax | $B,H,L,L => B,H,L,L$  | 0 | $3BHL^2$ | $BHL^2$ |
| ROPE | $B, H, L, d_q => B, H, L, d_q$ | 0 | $3BHLd_q=3BLd$ | $BLd$ |
| SwiGLU | $B,L,d => B,L,d$ | $3dd_{ff}$ | $6BLdd_{ff} + 6BLd_{ff}$ | $BLdd_{ff}$ |
| SiLU | $B,L,d_{ff} => B,L,d_{ff}$ | $0$ | $3BLd_{ff}$ | $BLd_{ff}$ |
| sigmoid | $B,L,d_{ff} => B,L,d_{ff}$ | $0$ | $4BLd_{ff}$ | $BLd_{ff}$ |

- a. Number of Parameters = $2Vd+d+n(4d^2+3dd_{ff}+2d)$. Total number of parameters: 1640452800~1.6B, Memory required (float32): 6.56 GB

- b. Total Matrix Multiplication Flops = $2BLdV+6BLdd_{ff}+8BLd^2+4BdL^2$

|Layer| Matrix Multiplication | FLOPS |
|------:|------: |:------|
| TransformerLM | output_proj | $2BLdV$ |
| TransformerBlock | FFN(SwiGLU) | $6BLdd_{ff}$ |
| MultiheadedSelfAttention | qkv_proj | $6BLd^2$ |
| | output_proj | $2BLd^2$ |
| | scaled_dot_product | $4BdL^2$ |


- c. 

    Total Matrix Multiplication FLOPs: 1786650296320~1786.65B,        
    TransformerLM.output_proj: 7.37%,        
    TransformerBlock.ffn: 54.76%,        
    MultiHeadedAttention: 37.86%,        
    MultiHeadedAttention.qkv_proj: 20.28%,        
    MultiHeadedAttention.output_proj: 6.76%,        
    MultiHeadedAttention.scaled_dot_product: 10.82%     


- d.

    gpt-2-small
    Total Matrix Multiplication FLOPs: 291648307200~291.65B,         
    TransformerLM.output_proj: 27.10%,         
    TransformerBlock.ffn: 39.76%,         
    MultiHeadedAttention: 33.13%,         
    MultiHeadedAttention.qkv_proj: 14.91%,         
    MultiHeadedAttention.output_proj: 4.97%,         
    MultiHeadedAttention.scaled_dot_product: 13.25%

    gpt-2-medium
    Total Matrix Multiplication FLOPs: 830172299264~830.17B,         
    TransformerLM.output_proj: 12.70%,         
    TransformerBlock.ffn: 50.05%,         
    MultiHeadedAttention: 37.25%,         
    MultiHeadedAttention.qkv_proj: 18.62%,         
    MultiHeadedAttention.output_proj: 6.21%,         
    MultiHeadedAttention.scaled_dot_product: 12.42%

    gpt-2-large
    Total Matrix Multiplication FLOPs: 1786650296320~1786.65B,         
    TransformerLM.output_proj: 7.37%,         
    TransformerBlock.ffn: 54.76%,         
    MultiHeadedAttention: 37.86%,         
    MultiHeadedAttention.qkv_proj: 20.28%,         
    MultiHeadedAttention.output_proj: 6.76%,         
    MultiHeadedAttention.scaled_dot_product: 10.82% 

    As the model size increases ffn layer is taking more flops.

- e.

    ==========GPT-2-XL===========

    With Context Length: 1024
    Total Matrix Multiplication FLOPs: 3405774848000~3405.77B,               
    TransformerLM.output_proj: 1.58%,               
    TransformerBlock.ffn: 59.41%,               
    MultiHeadedAttention: 39.01%,               
    MultiHeadedAttention.qkv_proj: 22.17%,               
    MultiHeadedAttention.output_proj: 7.39%,               
    MultiHeadedAttention.scaled_dot_product: 9.46%

    With Context Length: 16384
    Total Matrix Multiplication FLOPs: 131801808896000~131801.81B,               
    TransformerLM.output_proj: 0.65%,               
    TransformerBlock.ffn: 24.56%,               
    MultiHeadedAttention: 74.79%,               
    MultiHeadedAttention.qkv_proj: 9.16%,               
    MultiHeadedAttention.output_proj: 3.05%,               
    MultiHeadedAttention.scaled_dot_product: 62.57%

    As we increase the context length the scaled_dot_product is taking most of the flops.

# Problem (learning_rate_tuning): Tuning the learning rate (1 point)
For 1e2, the loss is minimized faster compared to 1e1, but for 1e3 it diverges.

# Problem (adamw_accounting): Resource accounting for training with AdamW (2 points)
Memory usage of Activation means the memory occupied by the intermediate values produced during the forward pass that need to be kept for the backward pass.

- $B$ : batch_size
- $L$ : seq_len
- $V$ : vocab_size
- $d$ : d_model
- $n$ : num_layers
- $d_q=d_k=d_v$ : q, k, v dimensions
- $H$ : num_heads ($H.d_q=d$)
- $d_{ff}=(8/3)d$ : dimention of feed-forward layer
- $n$ : num of MultiheadedAttention Layers

Memory Usage of Activations:

- TransformerLM: $BLd+2BLV+nZ$
    - TransformerBlock: $8BLd+4BLd_{ff}+2BHL^2=(18+2/3)BLd+2BHL^2=Z$
        - MultiHeadedSelfAttention: $5BLd+2BHL^2$
            - qkv projection: $3BLd$
            - $QK^T$: $BHL^2$
            - softmax: $BHL^2$
            - weighted sum: $BLd$
            - output_proj: $BLd$
        - FFN: $4BLd_{ff}+BLd$
        - RMSNorm(s): $2BLd$
    - FinalRMSNorm: $BLd$
    - OutputProj: $BLV$
    - CrossEntropy of logits: $BL$

- a.

|Component| No. Variables|
|:-----|:-----|
| Parameters | $2Vd+d+n(4d^2+3dd_{ff}+2d)=2Vd+d+n(12d^2+2d)=P$ |
| Gradients | $P$ |
| Optimizer State | $2P$ |
| Activations | $BLd+2BLV+n(18.67BLd+2BHL^2)$ |
| Total | $8Vd+4d+n(12d^2+2d)+BLd+2BLV+n(18.67BLd+2BHL^2)$ |

- b. 
    For GPT-2-XL, Total Memory required: 24.43 + (16.08)batch_size GB.
    
    In 80GB Memory, maximum batch size: 3.46

- c. Flops = $19P$

- d. 
    From previous question number of Matrix Multiplication Flops = $2BLdV+6BLdd_{ff}+8BLd^2+4BdL^2$
    Assuming this as the total number of FLOPs of forward pass, Total FLOPS in forward + backward + optimizer update = $3(2BLdV+6BLdd_{ff}+8BLd^2+4BdL^2)+19(2Vd+d+n(4d^2+3dd_{ff})$
    
    So For GPT-2-XL, Total Training Time: 170.37 hours, with H100 peak: 495.00 TFLOPS/s (with 50% MFU), batch_size: 1024,  steps: 400000.0

