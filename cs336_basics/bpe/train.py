from __future__ import annotations

from array import array
from collections import Counter
from itertools import pairwise
from typing import TypeAlias
import os
import gzip
from collections import Counter
from multiprocessing import get_context
from functools import partial
from tqdm import tqdm
import heapq
import regex as re
from functools import reduce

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

# def pretokenization_chunk(
#     boundary: tuple[int, int],
#     input_path: str,
#     special_tokens_pattern: re.Pattern,
#     pretokenization_pattern: re.Pattern,
# ) -> Counter[str]:
#     start, end = boundary
#     if str(input_path).endswith(".gz"):
#         opener = gzip.open
#     else:
#         opener = open
#     with opener(input_path, "rb") as file:
#         file.seek(start)
#         chunk = file.read(end - start)
#         chunk = chunk.decode("utf-8", errors="ignore")

#     pretokens: Counter[str] = Counter()
#     for doc in special_tokens_pattern.split(chunk):
#         pretokens.update(
#             match.group(0) for match in pretokenization_pattern.finditer(doc)
#         )
#     return pretokens

# def pretokenization(
#     input_path: str | None = None,
#     num_chunks: int = 1,
#     num_workers: int = 1,
#     special_tokens: list[str] = ["<|endoftext|>", "<|unknown|>"],
#     split_token: str = "<|endoftext|>",
#     pretokenization_pattern: str = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
#     mp_method: str = "forkserver",
# ) -> Counter[str]:
#     if str(input_path).endswith(".gz"):
#         opener = gzip.open
#     else:
#         opener = open
    
#     with opener(input_path, "rb") as file:
#         boundaries = find_chunk_boundaries(file=file, num_chunks=num_chunks, split_token=split_token.encode("utf-8"))

#     special_tokens_pattern = re.compile("|".join(re.escape(tok) for tok in special_tokens))
#     pretokenization_pattern = re.compile(pretokenization_pattern)
#     pretokens: Counter[str] = Counter()

#     if num_workers == 1:
#         for boundary in boundaries:
#             result = pretokenization_chunk(
#                 boundary=boundary,
#                 input_path=input_path,
#                 special_tokens_pattern=special_tokens_pattern,
#                 pretokenization_pattern=pretokenization_pattern,
#             )
#             pretokens.update(result)
#         return pretokens
    
#     ctx = get_context(mp_method)
#     pretokenization_func = partial(
#         pretokenization_chunk,
#         input_path=input_path,
#         special_tokens_pattern=special_tokens_pattern,
#         pretokenization_pattern=pretokenization_pattern,
#     )
#     with ctx.Pool(processes=num_workers) as pool:
#         for result in pool.imap_unordered(pretokenization_func, boundaries):
#             pretokens.update(result)

#     return pretokens

def pre_tokenize_chunk(chunk: str, special_pattern: re.Pattern, pretokenization_pattern: re.Pattern) -> dict[str, int]:
    """Regex tokenizes the chunk. Splits first on special tokens, then uses PAT."""
    freqs: dict[str, int] = {}
    sub_chunks = special_pattern.split(chunk) if special_pattern else [chunk]

    for sub_chunk in sub_chunks:
        for match in pretokenization_pattern.finditer(sub_chunk):
            freqs[match.group(0)] = freqs.get(match.group(0), 0) + 1

    return freqs

def merge_freq_dicts(dict1: dict[str, int], dict2: dict[str, int]) -> dict[str, int]:
    """Adds frequencies from dict2 into dict1."""
    result = dict1.copy()
    for key, value in dict2.items():
        result[key] = result.get(key, 0) + value
    return result


def pretokenization(
    input_path: str | None = None,
    num_chunks: int = 1,
    num_workers: int = 1,
    special_tokens: list[str] = ["<|endoftext|>", "<|unknown|>"],
    split_token: str = "<|endoftext|>",
    pretokenization_pattern: str = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
    mp_method: str = "forkserver",
) -> dict[str, int]:
    """
    Tokenizes a file in parallel and returns the aggregated frequency of each token.
    """
# def pre_tokenize(input_path: str, special_tokens: list[str]) -> dict[tuple[bytes], int]:
#     """
#     Splits a file into chunks aligned with <|endoftext|>, then tokenizes each chunk
#     in parallel. Returns aggregated frequency dict.
#     """
#     num_processes = mp.cpu_count()
#     pool = mp.Pool(processes=num_processes)
#     chunk_freqs = []
#     special_pattern = re.compile("|".join(re.escape(tok) for tok in special_tokens)) if special_tokens else None
    
    special_tokens_pattern = re.compile("|".join(re.escape(tok) for tok in special_tokens))
    pretokenization_pattern = re.compile(pretokenization_pattern)
    chunk_freqs = []
    ctx = get_context(mp_method)
    pool = ctx.Pool(processes=num_workers)

    if str(input_path).endswith(".gz"):
        opener = gzip.open
    else:
        opener = open

    with opener(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(file=f, num_chunks=num_chunks, split_token=split_token.encode("utf-8"))
        # Read each chunk in bytes, decode, then apply_async for parallel tokenization
        for (start, end) in boundaries:
            f.seek(start)
            chunk_bytes = f.read(end - start)
            chunk_str = chunk_bytes.decode("utf-8", errors="ignore")
            chunk_freqs.append(pool.apply_async(pre_tokenize_chunk, (chunk_str, special_tokens_pattern, pretokenization_pattern)))

    pool.close()
    pool.join()

    # Collect and merge partial results
    freq_dicts = [res.get() for res in chunk_freqs]
    combined_freqs = reduce(merge_freq_dicts, freq_dicts, {})
    return combined_freqs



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
        pretokens: Counter[str] | dict[str, int],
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
        pretokens: Counter[str] | dict[str, int],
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
    pretokens: Counter[str] | dict[str, int],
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

# class Pretoken:
#     def __init__(self, value: tuple[int, ...], freq: int):
#         self.value = value
#         self.freq = freq

#     def _search_pair(self, pair: tuple[int, int]) -> list[int]:
#         idx = []
#         prev = -3
#         for i in range(len(self.value) - 1):
#             if (self.value[i], self.value[i + 1]) == pair and i-1 != prev:
#                 idx.append(i)
#                 prev = i
#         return idx

#     def _merge(self, pair: tuple[int, int], merged_token: int) -> bool:
#         idx = self._search_pair(pair)
#         if len(idx) == 0:
#             return False
#         j = 0
#         newvalue: list[int] = []
#         while j < len(self.value):
#             if j in idx:
#                 newvalue.append(merged_token)
#                 j += 2
#             else:
#                 newvalue.append(self.value[j])
#                 j += 1
#         self.value = tuple(newvalue)
#         return True

# class Pair:
#     __slots__ = ["pair", "freq", "byte_values"]
#     def __init__(self, pair: tuple[int, int], freq: int, byte_values: tuple[bytes, bytes]):
#         self.pair = pair
#         self.freq = freq
#         self.byte_values = byte_values

#     def __lt__(self, other: "Pair") -> bool:
#         if self.freq == other.freq:
#             return self.byte_values > other.byte_values  # For deterministic behavior
#         return self.freq > other.freq  # For max-heap behavior

# def single_merge(
#     pretokens: list[Pretoken],
#     heap: list[Pair],
#     pair_counts: dict[tuple[int, int], int],
#     pair2ids: dict[tuple[int, int], set[int]],
#     id2pretoken: dict[int, Pretoken],
#     vocab: dict[int, bytes],
#     merges: list[tuple[bytes, bytes]],
# ) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
#     topPair = None
#     while heap:
#         candidate = heapq.heappop(heap)
#         if pair_counts.get(candidate.pair, 0) == candidate.freq:
#             topPair = candidate
#             break
#     if topPair is None:
#         print("All pairs have been merged. Total vocabulary size {}.".format(len(vocab)))
#         return vocab, merges

#     top = topPair.pair
#     byte_values = topPair.byte_values
#     new_token = len(vocab)
#     merges.append(byte_values)
#     vocab[new_token] = byte_values[0] + byte_values[1]

#     # Updates
#     #pair_counts.pop(top)
#     #ids = pair2ids[top].copy()  # Copy to avoid modification during iteration
#     #ids = pair2ids.pop(top)
#     ids = pair2ids[top].copy()
#     #print(top, len(ids))
#     #new_pairs = set()
#     updated_pairs = set()
#     for id in ids:
#         new_pairs = {}
#         prev_pairs = {}
#         pretoken = id2pretoken[id]
#         for i in range(len(pretoken.value) - 1):
#             pair = (pretoken.value[i], pretoken.value[i + 1])
#             prev_pairs[pair] = prev_pairs.get(pair, 0) + pretoken.freq
#             # if pair == top:
#             #     continue  # Skip the pair that is being merged
#             # pair_counts[pair] -= pretoken.freq
#             # pair2ids[pair].discard(id)
#             # if pair_counts[pair] <= 0:
#             #     pair_counts.pop(pair)
#                 #pair2ids.pop(pair)
            
#         pretoken._merge(pair=top, merged_token=new_token)
#         for i in range(len(pretoken.value) - 1):
#             pair = (pretoken.value[i], pretoken.value[i + 1])
#             new_pairs[pair] = new_pairs.get(pair, 0) + pretoken.freq
#             # pair_counts[pair] = pair_counts.get(pair, 0) + pretoken.freq
#             # if pair[0]==new_token or pair[1]==new_token:
#             #     new_pairs.add(pair)
#             # if pair not in pair2ids:
#             #     pair2ids[pair] = set()
#             # pair2ids[pair].add(id)
#         all_pairs = set(new_pairs.keys()) | set(prev_pairs.keys())
#         for pair in all_pairs:
#             delta = new_pairs.get(pair, 0) - prev_pairs.get(pair, 0)
#             if delta != 0:
#                 pair_counts[pair] = pair_counts.get(pair, 0) + delta
#                 if pair not in pair2ids:
#                     pair2ids[pair] = set()
#                 if new_pairs.get(pair, 0) > 0:
#                     pair2ids[pair].add(id)
#                 else:
#                     pair2ids[pair].discard(id)
#                 if pair_counts[pair] <= 0:
#                     pair_counts.pop(pair)
#                     pair2ids.pop(pair)
#                 updated_pairs.add(pair)
#         pretokens[id] = pretoken
#     #print(new_pairs)
#     # Pushing newly created pairs to the heap
#     assert top not in pair_counts, f"pair_counts[top]={pair_counts[top]}"
#     for pair in updated_pairs:
#         if pair_counts.get(pair, 0) > 0:
#             heapq.heappush(heap, Pair(pair, pair_counts[pair], (vocab[pair[0]], vocab[pair[1]])))
#     return vocab, merges

# def merging(pretokens: Counter[str],
#             vocab: dict[int, bytes], 
#             vocab_size: int,
#             merges: list[tuple[bytes, bytes]] | None = None) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
#     pretokens = [Pretoken(value=tuple(pretoken.encode("utf-8")), freq=freq) for pretoken, freq in pretokens.items()]
#     merges = [] if merges is None else merges
#     pair_counts: dict[tuple[int, int], int] = {}
#     pair2ids: dict[tuple[int, int], set[int]] = {}
#     id2pretoken = {i: pretoken for i, pretoken in enumerate(pretokens)}
#     # initialization
#     for id, pretoken in id2pretoken.items():
#         k = len(pretoken.value)
#         for i in range(k - 1):
#             pair = (pretoken.value[i], pretoken.value[i + 1])
#             pair_counts[pair] = pair_counts.get(pair, 0) + pretoken.freq
#             if pair not in pair2ids:
#                 pair2ids[pair] = set()
#             pair2ids[pair].add(id)
    
#     heap = [Pair(pair, freq, (vocab[pair[0]], vocab[pair[1]])) for pair, freq in pair_counts.items()]
#     heapq.heapify(heap)
#     with tqdm(total=vocab_size - len(vocab), desc="Merging pairs...") as pbar:
#         while len(vocab) < vocab_size:
#             if len(pair_counts) == 0:
#                 print(f"All pairs have been merged. Total vocabulary size {len(vocab)}.")
#                 break
#             vocab, merges = single_merge(pretokens, heap, pair_counts, pair2ids, id2pretoken, vocab, merges)
#             if len(heap)>4*len(pair_counts):
#                 heap = [Pair(pair, freq, (vocab[pair[0]], vocab[pair[1]])) for pair, freq in pair_counts.items()]
#                 heapq.heapify(heap)
#             pbar.update(1)
#     return vocab, merges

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
    pretokens = pretokenization(
        input_path=input_path,
        num_chunks=num_chunks,
        num_workers=num_workers,
        special_tokens=special_tokens,
        split_token=split_token,
        pretokenization_pattern=pretokenization_pattern,
        mp_method=mp_method,
    ) # Counter[str]
    logger.info(f"Pretokenization completed. Number of unique pretokens: {len(pretokens)}")
    logger.info(f"Starting merging to reach vocab size {vocab_size}...")
    # Merging
    vocab, merges = merging(pretokens=pretokens, vocab=vocab, vocab_size=vocab_size, heap_rebuild_ratio= heap_rebuild_ratio, merges=None)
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
