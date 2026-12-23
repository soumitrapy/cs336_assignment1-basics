from asyncio import tasks
import gzip
from collections import Counter
from typing import BinaryIO
from multiprocessing import get_context
from functools import partial
from tqdm import tqdm
import heapq
import regex as re

from cs336_basics.bpe.utils import find_chunk_boundaries

from cs336_basics.utils.config_utils import load_config
from cs336_basics.utils.logging_utils import get_logger
from cs336_basics.config import BPETrainingConfig

from cs336_basics.bpe.utils import save_vocab_and_merges

def initialize_vocab(special_tokens: list[bytes] | None = None) -> dict[int, bytes]:
    vocab = {i: bytes([i]) for i in range(256)}
    if special_tokens is not None:
        for token in special_tokens:
            if token not in vocab.values():
                vocab[len(vocab)] = token
    return vocab

def pretokenization_chunk(
    boundary: tuple[int, int],
    input_path: str,
    special_tokens_pattern: bytes,
    pretokenization_pattern: bytes,
) -> Counter[bytes]:
    start, end = boundary
    if str(input_path).endswith(".gz"):
        with gzip.open(input_path, "rb") as file:
            file.seek(start)
            chunk = file.read(end - start)
    else:
        with open(input_path, "rb") as file:
            file.seek(start)
            chunk = file.read(end - start)

    docs = re.split(special_tokens_pattern, chunk)
    regex_pattern = re.compile(pretokenization_pattern)
    pretokens: Counter[bytes] = Counter()
    for doc in docs:
        for match in regex_pattern.finditer(doc):
            pretokens[match.group(0)] += 1
    return pretokens

def pretokenization(
    input_path: str | None = None,
    num_chunks: int = 1,
    special_tokens: list[bytes] = [b"<|endoftext|>", b"<|unknown|>"],
    split_token: bytes = b"<|endoftext|>",
    pretokenization_pattern: bytes = br"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
) -> Counter[bytes]:
    if str(input_path).endswith(".gz"):
        with gzip.open(input_path, "rb") as file:
            boundaries = find_chunk_boundaries(file=file, num_chunks=num_chunks, split_token=split_token)
    else:
        with open(input_path, "rb") as file:
            boundaries = find_chunk_boundaries(file=file, num_chunks=num_chunks, split_token=split_token)

    special_tokens_pattern = b"|".join(re.escape(tok) for tok in special_tokens)
    pretokens: Counter[bytes] = Counter()

    try:
        ctx = get_context("fork")
    except ValueError:
        ctx = get_context("spawn")

    pretokenization_func = partial(
        pretokenization_chunk,
        input_path=input_path,
        special_tokens_pattern=special_tokens_pattern,
        pretokenization_pattern=pretokenization_pattern,
    )
    with ctx.Pool(processes=num_chunks) as pool:
        for result in pool.imap_unordered(pretokenization_func, boundaries):
            pretokens.update(result)

    return pretokens

    # final_pretokens = [Pretoken(value=tuple(pretoken), freq=freq) for pretoken, freq in pretokens.items()]
    # return final_pretokens
    # ctx = get_context("spawn")
    # with ctx.Pool(processes=num_chunks) as pool:
    #     results = pool.starmap(pretokenization_chunk, [(chunk, special_tokens_pattern, pretokenization_pattern) for chunk in chunks])
    # pretokens = []
    # for result in results:
    #     for pretoken, freq in result.items():
    #         pretokens.append(Pretoken(value=pretoken, freq=freq))
    # return pretokens

class Pretoken:
    def __init__(self, value: tuple[int, ...], freq: int):
        self.value = value
        self.freq = freq

    def _search_pair(self, pair: tuple[int, int]) -> list[int]:
        idx = []
        prev = -3
        for i in range(len(self.value) - 1):
            if (self.value[i], self.value[i + 1]) == pair and i-1 != prev:
                idx.append(i)
                prev = i
        return idx

    def _merge(self, pair: tuple[int, int], merged_token: int) -> bool:
        idx = self._search_pair(pair)
        if len(idx) == 0:
            return False
        j = 0
        newvalue: list[int] = []
        while j < len(self.value):
            if j in idx:
                newvalue.append(merged_token)
                j += 2
            else:
                newvalue.append(self.value[j])
                j += 1
        self.value = tuple(newvalue)
        return True

class Pair:
    __slots__ = ["pair", "freq", "byte_vals"]
    def __init__(self, pair: tuple[int, int], freq: int, byte_vals: tuple[bytes, bytes]):
        self.pair = pair
        self.freq = freq
        self.byte_vals = byte_vals

    def __lt__(self, other: "Pair") -> bool:
        if self.freq == other.freq:
            return self.byte_vals > other.byte_vals  # For deterministic behavior
        return self.freq > other.freq  # For max-heap behavior

def single_merge(
    pretokens: list[Pretoken],
    heap: list[Pair],
    pair_counts: dict[tuple[int, int], int],
    pair2ids: dict[tuple[int, int], set[int]],
    id2pretoken: dict[int, Pretoken],
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    topPair = None
    while heap:
        candidate = heapq.heappop(heap)
        if pair_counts.get(candidate.pair, 0) == candidate.freq:
            topPair = candidate
            break
    if topPair is None:
        print("All pairs have been merged. Total vocabulary size {}.".format(len(vocab)))
        return vocab, merges

    top = topPair.pair
    byte_vals = topPair.byte_vals
    new_token = len(vocab)
    merges.append(byte_vals)
    vocab[new_token] = byte_vals[0] + byte_vals[1]

    # Updates
    #pair_counts.pop(top)
    #ids = pair2ids[top].copy()  # Copy to avoid modification during iteration
    #ids = pair2ids.pop(top)
    ids = pair2ids[top].copy()
    #print(top, len(ids))
    #new_pairs = set()
    updated_pairs = set()
    for id in ids:
        new_pairs = {}
        prev_pairs = {}
        pretoken = id2pretoken[id]
        for i in range(len(pretoken.value) - 1):
            pair = (pretoken.value[i], pretoken.value[i + 1])
            prev_pairs[pair] = prev_pairs.get(pair, 0) + pretoken.freq
            # if pair == top:
            #     continue  # Skip the pair that is being merged
            # pair_counts[pair] -= pretoken.freq
            # pair2ids[pair].discard(id)
            # if pair_counts[pair] <= 0:
            #     pair_counts.pop(pair)
                #pair2ids.pop(pair)
            
        pretoken._merge(pair=top, merged_token=new_token)
        for i in range(len(pretoken.value) - 1):
            pair = (pretoken.value[i], pretoken.value[i + 1])
            new_pairs[pair] = new_pairs.get(pair, 0) + pretoken.freq
            # pair_counts[pair] = pair_counts.get(pair, 0) + pretoken.freq
            # if pair[0]==new_token or pair[1]==new_token:
            #     new_pairs.add(pair)
            # if pair not in pair2ids:
            #     pair2ids[pair] = set()
            # pair2ids[pair].add(id)
        all_pairs = set(new_pairs.keys()) | set(prev_pairs.keys())
        for pair in all_pairs:
            delta = new_pairs.get(pair, 0) - prev_pairs.get(pair, 0)
            if delta != 0:
                pair_counts[pair] = pair_counts.get(pair, 0) + delta
                if pair not in pair2ids:
                    pair2ids[pair] = set()
                if new_pairs.get(pair, 0) > 0:
                    pair2ids[pair].add(id)
                else:
                    pair2ids[pair].discard(id)
                if pair_counts[pair] <= 0:
                    pair_counts.pop(pair)
                    pair2ids.pop(pair)
                updated_pairs.add(pair)
        pretokens[id] = pretoken
    #print(new_pairs)
    # Pushing newly created pairs to the heap
    assert top not in pair_counts, f"pair_counts[top]={pair_counts[top]}"
    for pair in updated_pairs:
        if pair_counts.get(pair, 0) > 0:
            heapq.heappush(heap, Pair(pair, pair_counts[pair], (vocab[pair[0]], vocab[pair[1]])))
    return vocab, merges

def merging(pretokens: Counter[bytes],
            vocab: dict[int, bytes], 
            vocab_size: int,
            merges: list[tuple[bytes, bytes]] | None = None) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    pretokens = [Pretoken(value=tuple(pretoken), freq=freq) for pretoken, freq in pretokens.items()]
    merges = [] if merges is None else merges
    pair_counts: dict[tuple[int, int], int] = {}
    pair2ids: dict[tuple[int, int], set[int]] = {}
    id2pretoken = {i: pretoken for i, pretoken in enumerate(pretokens)}
    # initialization
    for id, pretoken in id2pretoken.items():
        k = len(pretoken.value)
        for i in range(k - 1):
            pair = (pretoken.value[i], pretoken.value[i + 1])
            pair_counts[pair] = pair_counts.get(pair, 0) + pretoken.freq
            if pair not in pair2ids:
                pair2ids[pair] = set()
            pair2ids[pair].add(id)
    
    heap = [Pair(pair, freq, (vocab[pair[0]], vocab[pair[1]])) for pair, freq in pair_counts.items()]
    heapq.heapify(heap)
    with tqdm(total=vocab_size - len(vocab), desc="Merging pairs...") as pbar:
        while len(vocab) < vocab_size:
            if len(pair_counts) == 0:
                print(f"All pairs have been merged. Total vocabulary size {len(vocab)}.")
                break
            vocab, merges = single_merge(pretokens, heap, pair_counts, pair2ids, id2pretoken, vocab, merges)
            if len(heap)>4*len(pair_counts):
                heap = [Pair(pair, freq, (vocab[pair[0]], vocab[pair[1]])) for pair, freq in pair_counts.items()]
                heapq.heapify(heap)
            pbar.update(1)
    return vocab, merges

def train_bpe(
        input_path: str,
        vocab_size: int = 10000,
        special_tokens: list[str] = ["<|endoftext|>", "<|unknown|>"],
        split_token: str = "<|endoftext|>",
        num_chunks: int = 4,
        pretokenization_pattern: str = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
        checkpoint_dir: str | None = "checkpoints",
        log_path: str = "logs/bpe_training.log",
    ) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    # initialize vocabulary with all bytes and special tokens
    special_tokens = [tok.encode("utf-8") for tok in special_tokens]
    split_token = split_token.encode("utf-8")
    pretokenization_pattern = pretokenization_pattern.encode("utf-8")
    logger = get_logger(name="BPE Training", path=log_path)
    logger.info(f"Training on: file: {input_path}, vocab size: {vocab_size}, special_tokens: {special_tokens}, chunks: {num_chunks}")
    logger.info("vocabulary initializing...")
    vocab = initialize_vocab(special_tokens)
    logger.info("vocabulary initialized.")

    # pretokenization
    logger.info(f"Pretokenizing with {num_chunks} chunk(s)...")
    pretokens = pretokenization(
        input_path=input_path,
        num_chunks=num_chunks,
        special_tokens=special_tokens,
        split_token=split_token,
        pretokenization_pattern=pretokenization_pattern,
    ) # Counter[bytes]
    logger.info(f"Pretokenization completed. Number of unique pretokens: {len(pretokens)}")
    logger.info(f"Starting merging to reach vocab size {vocab_size}...")
    # Merging
    vocab, merges = merging(pretokens=pretokens, vocab=vocab, vocab_size=vocab_size, merges=None)
    logger.info(f"Merging completed. Final vocabulary size: {len(vocab)}")
    if checkpoint_dir:
        logger.info(f"Saving vocabulary and merges to checkpoint directory: {checkpoint_dir}")
        save_vocab_and_merges(vocab=vocab, merges=merges, checkpoint_dir=checkpoint_dir)
        logger.info("Vocabulary and merges saved.")
    return vocab, merges


def main(**kwargs):
    if "config_path" in kwargs:
        config_path = kwargs.pop("config_path")
        config = load_config(config_path, kwargs)
    else:
        config = kwargs
    config = BPETrainingConfig(**config)
    vocab, merges = train_bpe(
        input_path=config.input_path,
        vocab_size=config.vocab_size,
        special_tokens=config.special_tokens,
        split_token=config.split_token,
        num_chunks=config.num_chunks,
        pretokenization_pattern=config.pretokenization_pattern,
        checkpoint_dir=config.checkpoint_dir,
        log_path=config.log_path,
    )


if __name__ == "__main__":
    import fire
    import time
    import tracemalloc
    import cProfile
    import pstats

    #tracemalloc.start()
    start_time = time.time()
    #profiler = cProfile.Profile()
    #profiler.enable()
    fire.Fire(main)
    #profiler.disable()
    #stats = pstats.Stats(profiler).sort_stats('cumtime')
    #stats.print_stats(30)  # Print the top 10 functions by cumulative time
    end_time = time.time()
    #current, peak = tracemalloc.get_traced_memory()
    print(f"Time taken: {end_time - start_time} seconds")
    #print(f"Current memory usage: {current / 10**6} MB; Peak: {peak / 10**6} MB")
