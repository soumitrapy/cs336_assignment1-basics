from __future__ import annotations
import time
from array import array
from collections import Counter
from itertools import pairwise
from typing import TypeAlias
import os
import gzip
from collections import Counter
from multiprocessing import get_context, pool
from functools import partial
from tqdm import tqdm
import heapq
import regex as re

from cs336_basics.bpe.utils import find_chunk_boundaries
from cs336_basics.utils.config_utils import load_config
from cs336_basics.utils.logging_utils import get_logger
from cs336_basics.config import BPETrainingConfig
from cs336_basics.bpe.utils import save_vocab_and_merges

Pair: TypeAlias = tuple[int, int]

def initialize_vocab(special_tokens: list[str] | None = None) -> dict[int, bytes]:
    vocab = {i: bytes([i]) for i in range(256)}
    if special_tokens is not None:
        for token in special_tokens:
            if token.encode("utf-8") not in vocab.values():
                vocab[len(vocab)] = token.encode("utf-8")
    return vocab

_WORKER_FILE = None
_SPECIAL_TOKENS_PATTERN = None
_PRETOKENIZATION_PATTERN = None

def init_worker(
        input_path: str,
        special_tokens: list[str],
        pretokenization_pattern: str,
) -> None:
    global _WORKER_FILE, _SPECIAL_TOKENS_PATTERN, _PRETOKENIZATION_PATTERN
    if str(input_path).endswith(".gz"):
        _WORKER_FILE = gzip.open(input_path, "rb")
    else:
        _WORKER_FILE = open(input_path, "rb")
    _SPECIAL_TOKENS_PATTERN = re.compile("|".join(re.escape(tok) for tok in special_tokens))
    _PRETOKENIZATION_PATTERN = re.compile(pretokenization_pattern)

def worker_pretokenization(
    boundary: tuple[int, int],
) -> Counter[str]:
    start, end = boundary
    _WORKER_FILE.seek(start)
    chunk = _WORKER_FILE.read(end - start)
    chunk = chunk.decode("utf-8", errors="ignore")

    pretokens: Counter[str] = Counter()
    for doc in _SPECIAL_TOKENS_PATTERN.split(chunk):
        pretokens.update(
            match.group(0) for match in _PRETOKENIZATION_PATTERN.finditer(doc)
        )
    return pretokens

def pretokenization(
    input_path: str | None = None,
    num_chunks: int = 1,
    num_workers: int = 1,
    special_tokens: list[str] = ["<|endoftext|>", "<|unknown|>"],
    split_token: str = "<|endoftext|>",
    pretokenization_pattern: str = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
    mp_method: str = "forkserver",
) -> Counter[str]:
    if str(input_path).endswith(".gz"):
        opener = gzip.open
    else:
        opener = open
    
    with opener(input_path, "rb") as file:
        boundaries = find_chunk_boundaries(file=file, num_chunks=num_chunks, split_token=split_token.encode("utf-8"))

    pretokens: Counter[str] = Counter()

    if num_workers <= 1:
        init_worker(input_path, special_tokens, pretokenization_pattern)
        for boundary in boundaries:
            result = worker_pretokenization(boundary)
            pretokens.update(result)
        return pretokens
    
    ctx = get_context(mp_method)
    with ctx.Pool(
        processes=num_workers,
        initializer=init_worker,
        initargs=(input_path, special_tokens, pretokenization_pattern)
    ) as pool:
        for result in pool.imap_unordered(worker_pretokenization, boundaries, chunksize=1):
            pretokens.update(result)
    return pretokens

class LinkedPretokens:
    """
    Position-aware BPE pretoken storage using
    array-backed doubly linked lists.
    """

    __slots__ = (
        "tokens",
        "prev",
        "next",
        "owner",
        "frequencies",
        "pair_positions",
        "pair_counts",
    )

    def __init__(
        self,
        pretokens: Counter[str],
    ) -> None:

        self.tokens = array("I")    # token IDs of all pretokens concatenated
        self.owner = array("I")     # corresponding pretoken ID of each token in self.tokens
        self.next = array("q")      # next node indices for doubly linked list
        self.prev = array("q")      # previous node indices for doubly linked list
        self.frequencies = array("Q")   # frequency counts of each pretoken

        self.pair_positions: dict[Pair, set[int]] = {} # pair -> set of left node indices
        self.pair_counts: dict[Pair, int] = {} # pair -> total frequency count
        self._initialize(pretokens)
        """
        Suppose we have pretokens: [1,2,3], [4,5], [6,2,3,9] with frequencies 10, 20, 30 respectively. then:
        self.tokens = [1,2,3,4,5,6,2,3,9]
        self.owner = [0,0,0,1,1,2,2,2,2]
        self.prev = [-1,0,1,-1,3,-1,5,6,7]
        self.next = [1,2,-1,4,-1,6,7,8,-1]
        self.frequencies = [10,20,30]

        self.pair_positions = {(1,2): {0}, (2,3): {1,6}, (4,5): {3}, (6,2): {5}, (3,9): {7}}
        self.pair_counts = {(1,2): 10, (2,3): 40, (4,5): 20, (6,2): 30, (3,9): 30}
        """

    def _initialize(
        self,
        pretokens: Counter[str],
    ) -> None:
        
        for pretoken, freq in pretokens.items():
            if freq <= 0:
                continue
            value = pretoken.encode("utf-8") # bytes values
            if not value:
                continue
            pretoken_id = len(self.frequencies) # Basically number of pretokens added so far
            self.frequencies.append(freq)
            start = len(self.tokens)
            n = len(value)

            for i, token in enumerate(value):
                idx = start + i
                self.tokens.append(token)
                self.owner.append(pretoken_id)

                self.prev.append(idx - 1 if i > 0 else -1)
                self.next.append(idx + 1 if i < n-1 else -1)

                if i < n - 1:
                    pair = (value[i], value[i + 1])
                    positions = self.pair_positions.get(pair, None)
                    if positions is None:
                        self.pair_positions[pair] = {idx}
                    else:
                        positions.add(idx)
                    
                    self.pair_counts[pair] = self.pair_counts.get(pair, 0) + freq

    # Registers a pair at a given position and increases its weighted frequency by the pretoken's frequency.
    def _add_pair(
        self,
        left: int,
        updated_pairs: set[Pair],
    ) -> None:

        right = self.next[left]
        if right == -1:
            return
        pair = (self.tokens[left], self.tokens[right])
        freq = self.frequencies[self.owner[left]]

        positions = self.pair_positions.get(pair)
        if positions is None:
            self.pair_positions[pair] = {left}
        else:
            positions.add(left)
        self.pair_counts[pair] = self.pair_counts.get(pair, 0) + freq

        updated_pairs.add(pair)

    # Unregisters a pair at a given position and decreases its weighted frequency. Deletes the pair from tracking if necessary.
    def _remove_pair(
        self,
        left: int,
        updated_pairs: set[Pair],
    ) -> None:

        right = self.next[left]
        if right == -1:
            return
        
        pair = (self.tokens[left], self.tokens[right])
        freq = self.frequencies[self.owner[left]]

        self.pair_positions[pair].remove(left)
        self.pair_counts[pair] = self.pair_counts[pair] - freq
        if self.pair_counts[pair] <= 0:
            del self.pair_counts[pair]
            del self.pair_positions[pair]

        updated_pairs.add(pair)

    def _merge_at(
        self,
        left: int,
        new_token: int,
        updated_pairs: set[Pair],
    ) -> None:

        right = self.next[left]

        before = self.prev[left]
        after = self.next[right]

        # Remove old pair occurrences.

        if before != -1:
            self._remove_pair(
                before,
                updated_pairs,
            )

        self._remove_pair(
            left,
            updated_pairs,
        )

        if after != -1:
            self._remove_pair(
                right,
                updated_pairs,
            )

        # Replace left + right with new_token,
        # reusing the left node.
        self.tokens[left] = new_token
        self.next[left] = after
        if after != -1:
            self.prev[after] = left

        # Deactivate right.
        self.prev[right] = -1
        self.next[right] = -1

        # Register new pair occurrences.
        if before != -1:
            self._add_pair(
                before,
                updated_pairs,
            )

        if after != -1:
            self._add_pair(
                left,
                updated_pairs,
            )

    # Performs one actual merge at a specific position. Updates neighboring pairs and linked-list pointers locally.
    def merge(
        self,
        pair: Pair,
        new_token: int,
    ) -> set[Pair]:

        updated_pairs: set[Pair] = set()
        positions = self.pair_positions.get(pair)
        if not positions:
            return updated_pairs
        positions = sorted(positions)   # Deterministic left-to-right merging.
        
        a, b = pair
        for left in positions:
            right = self.next[left]

            # Removed node or no active successor.
            if right == -1:
                continue

            # Previous merges may have invalidated
            # this original occurrence.
            if (
                self.tokens[left] != a
                or self.tokens[right] != b
            ):
                continue

            self._merge_at(
                left=left,
                new_token=new_token,
                updated_pairs=updated_pairs,
            )

        return updated_pairs

class HeapNode:

    __slots__ = (
        "pair",
        "freq",
        "byte_values",
    )

    def __init__(
        self,
        pair: Pair,
        freq: int,
        byte_values: tuple[bytes, bytes],
    ) -> None:

        self.pair = pair
        self.freq = freq
        self.byte_values = byte_values

    def __lt__(
        self,
        other: HeapNode,
    ) -> bool:

        # Highest frequency first.
        if self.freq != other.freq:
            return self.freq > other.freq

        # Lexicographically greatest byte pair first.
        return self.byte_values > other.byte_values

class PairHeap:

    __slots__ = (
        "heap",
    )

    def __init__(
        self,
        pair_counts: dict[Pair, int],
        vocab: dict[int, bytes],
    ) -> None:
        self.heap = [
            HeapNode(
                pair=pair,
                freq=freq,
                byte_values=(vocab[pair[0]], vocab[pair[1]]),
            )
            for pair, freq in pair_counts.items()
        ]

        heapq.heapify(self.heap)

    def maxheappop(
            self,
            pair_counts: dict[Pair, int],
    ) -> Pair | None:
        
        while self.heap:
            candidate = heapq.heappop(self.heap)
            if pair_counts.get(candidate.pair, -1) == candidate.freq:
                return candidate.pair
        return None

    def add_pairs(
            self,
            pairs: set[Pair],
            pair_counts: dict[Pair, int],
            vocab: dict[int, bytes]
    ) -> None:
        for pair in pairs:
            if pair_counts.get(pair, 0) > 0:
                heapq.heappush(
                    self.heap,
                    HeapNode(
                        pair=pair,
                        freq=pair_counts[pair],
                        byte_values=(vocab[pair[0]], vocab[pair[1]]),
                    ),
                )

    def __len__(self) -> int:
        return len(self.heap)
    
def merging(
    pretokens: Counter[str],
    vocab: dict[int, bytes],
    vocab_size: int,
    heap_rebuild_ratio: int = 4,
    merges: list[tuple[bytes, bytes]] | None = None,
) -> tuple[
    dict[int, bytes],
    list[tuple[bytes, bytes]],
]:

    if merges is None:
        merges = []

    if vocab_size < len(vocab):
        raise ValueError(
            f"Requested vocab_size={vocab_size}, "
            f"but initial vocabulary already "
            f"contains {len(vocab)} tokens."
        )

    if heap_rebuild_ratio < 1:
        raise ValueError(
            "heap_rebuild_ratio must be >= 1"
        )

    # Initialize linked pretokens and exact
    # pair occurrence positions.
    Pretokens = LinkedPretokens(pretokens)

    pair_counts = Pretokens.pair_counts

    # Initialize max-heap.
    heap = PairHeap(
        pair_counts=pair_counts,
        vocab=vocab,
    )

    with tqdm(
        total=vocab_size - len(vocab),
        desc="Merging pairs...",
        unit="merge",
    ) as pbar:

        while len(vocab) < vocab_size:

            if not Pretokens.pair_counts:
                break
            # Find the globally most frequent pair.
            top_pair = heap.maxheappop(Pretokens.pair_counts)

            if top_pair is None:
                print(
                    "All pairs have been merged. "
                    f"Total vocabulary size {len(vocab)}."
                )
                break

            a, b = top_pair

            # Create new vocabulary token.
            new_token = len(vocab)
            vocab[new_token] = vocab[a] + vocab[b]
            merges.append((vocab[a], vocab[b]))

            # Merge only the indexed occurrences.
            updated_pairs = Pretokens.merge(
                pair=top_pair,
                new_token=new_token,
            )

            # The selected pair must disappear completely.
            assert top_pair not in pair_counts, (
                f"Selected pair {top_pair} "
                "still exists after merging."
            )

            # Periodically rebuild the heap to remove stale entries and maintain efficiency.
            if (pair_counts and len(heap)> heap_rebuild_ratio * len(pair_counts)):
                heap = PairHeap(
                    pair_counts=Pretokens.pair_counts,
                    vocab=vocab,
                )

            # Push updated pairs to the heap
            heap.add_pairs(
                pairs=updated_pairs,
                pair_counts=Pretokens.pair_counts,
                vocab=vocab,
            )
            pbar.update(1)

    return vocab, merges

def train_bpe(
        input_path: str,
        vocab_size: int = 10000,
        special_tokens: list[str] = ["<|endoftext|>", "<|unknown|>"],
        split_token: str = "<|endoftext|>",
        num_chunks: int = 4,
        num_workers: int | None = None,
        pretokenization_pattern: str = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
        mp_method: str = "forkserver",
        heap_rebuild_ratio: int = 4,
        checkpoint_dir: str | None = "checkpoints",
        log_path: str = "logs/bpe_training.log",
    ) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    special_tokens = sorted(special_tokens, key=len, reverse=True)
    num_workers = os.cpu_count() if num_workers is None else num_workers
    
    logger = get_logger(name="BPE Training", path=log_path)
    logger.info(f"Training on: file: {input_path}, vocab size: {vocab_size}, special_tokens: {special_tokens}, chunks: {num_chunks}, workers: {num_workers}")
    logger.info("vocabulary initializing...")
    vocab = initialize_vocab(special_tokens)
    logger.info("vocabulary initialized.")

    # pretokenization
    logger.info(f"Pretokenizing with {num_chunks} chunk(s) and {num_workers} worker(s)...")
    start_time = time.time()
    pretokens = pretokenization(
        input_path=input_path,
        num_chunks=num_chunks,
        num_workers=num_workers,
        special_tokens=special_tokens,
        split_token=split_token,
        pretokenization_pattern=pretokenization_pattern,
        mp_method=mp_method,
    ) # Counter[str]
    logger.info(f"Pretokenization completed. Number of unique pretokens: {len(pretokens)}, time taken: {time.time() - start_time:.2f} seconds")
    logger.info(f"Starting merging to reach vocab size {vocab_size}...")
    start_time = time.time()
    # Merging
    vocab, merges = merging(pretokens=pretokens, vocab=vocab, vocab_size=vocab_size, heap_rebuild_ratio= heap_rebuild_ratio, merges=None)
    logger.info(f"Merging completed. Final vocabulary size: {len(vocab)}, time taken: {time.time() - start_time:.2f} seconds")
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
        num_workers=config.num_workers,
        pretokenization_pattern=config.pretokenization_pattern,
        mp_method=config.mp_method,
        heap_rebuild_ratio=config.heap_rebuild_ratio,
        checkpoint_dir=config.checkpoint_dir,
        log_path=config.log_path,
    )

if __name__ == "__main__":
    import fire
    import time
    import tracemalloc
    import cProfile
    import pstats

    start_time = time.time()
    fire.Fire(main)
    end_time = time.time()
    print(f"Time taken: {end_time - start_time} seconds")

    #tracemalloc.start()
    #start_time = time.time()
    #profiler = cProfile.Profile()
    #profiler.enable()
    #fire.Fire(main)
    #profiler.disable()
    #stats = pstats.Stats(profiler).sort_stats('cumtime')
    #stats.print_stats(30)  # Print the top 10 functions by cumulative time
    #end_time = time.time()
    #current, peak = tracemalloc.get_traced_memory()
    #print(f"Time taken: {end_time - start_time} seconds")
    #print(f"Current memory usage: {current / 10**6} MB; Peak: {peak / 10**6} MB")
