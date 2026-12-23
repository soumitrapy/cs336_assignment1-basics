# CS336 Spring 2025 Assignment 1: Basics

For a full description of the assignment, see the assignment handout at
[cs336_assignment1_basics.pdf](./cs336_assignment1_basics.pdf)

If you see any issues with the assignment handout or code, please feel free to
raise a GitHub issue or open a pull request with a fix.

## Setup

### Environment
We manage our environments with `uv` to ensure reproducibility, portability, and ease of use.
Install `uv` [here](https://github.com/astral-sh/uv#installation) (recommended), or run `pip install uv`/`brew install uv`.
We recommend reading a bit about managing projects in `uv` [here](https://docs.astral.sh/uv/guides/projects/#managing-dependencies) (you will not regret it!).

You can now run any code in the repo using
```sh
uv run <python_file_path>
```
and the environment will be automatically solved and activated when necessary.

### Run unit tests


```sh
uv run pytest
```

Initially, all tests should fail with `NotImplementedError`s.
To connect your implementation to the tests, complete the
functions in [./tests/adapters.py](./tests/adapters.py).

### Download data
Download the TinyStories data and a subsample of OpenWebText

``` sh
mkdir -p data
cd data

wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt

wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz
gunzip owt_train.txt.gz
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz
gunzip owt_valid.txt.gz

cd ..
```

### BPE Training
```sh
uv run python -m cs336_basics.bpe.train --config_path=configs/bpe_training_config.yaml

uv run --with wrapt python -m cs336_basics.bpe.train --input_path="data/TinyStoriesV2-GPT4-train.txt" --num_workers=4 --num_chunks=12 --vocab_size=10000 --checkpoint_dir="checkpoints/tinystories_tokenizer"
```

### Tokenization
```python
import time
import os
import numpy as np

from cs336_basics.bpe.tokenizer import BPETokenizer
tokenizer = BPETokenizer.from_file(vocab_filepath = "checkpoints/tinystories_tokenizer/vocab.json", merges_filepath = "checkpoints/tinystories_tokenizer/merges.txt", special_tokens=['<|endoftext|>'], cache_size=2048)

output_filename = "data/TinyStoriesV2-GPT4-valid-tokenized.bin"
input_filename = "data/TinyStoriesV2-GPT4-valid.txt"

with open(output_filename, "wb") as output_file:
    ids = np.empty(100_000, dtype=np.uint16)  # Preallocate space for 10 million IDs
    count = 0
    start_time = time.time()
    prev_min=0
    total_tokens = 0
    with open(input_filename, "r", encoding="utf-8") as input_file:
        for token_id in tokenizer.encode_iterable(input_file, num_workers = os.cpu_count(), batch_size = 1024*1024, cache_size=12*1024):
            ids[count] = token_id
            count += 1
            total_tokens += 1
            if count==len(ids):
                ids.tofile(output_file)
                count = 0
            total_time = (time.time() - start_time)/60
            if total_time-prev_min > 1:
                print(f"total_time: {total_time:.2f} min, tokens: {total_tokens}, throughput: {total_tokens/total_time:.2f} tokens/min")
                prev_min = total_time

        if count > 0:
            ids[:count].tofile(output_file)
        print(f"total_time: {(time.time()-start_time)/60} min, total_tokens:{total_tokens}")
```

### Model Training
```sh
uv run python -m cs336_basics.train.trainer --config_path=configs/training_config.yaml

uv run python -m cs336_basics.train.trainer --device=cuda --logging.use_wandb --model.num_layers=2 --model.num_heads=2 --steps=100 --val_interval=10 --val_size=15 --checkpoint_interval=10 --max_checkpoints=3 --logging.name=dec13steps100 
```

### Inference
```python
from cs336_basics.inference import decoding
text = "Jack is a good boy"
decoding(prompt = text, model = model, tokenizer = tinystories_tokenizer, tau = .30, p = 0.9, max_new_tokens = 100, device="cuda")
```