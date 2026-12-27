import regex as re
import numpy as np
import os
import time
from typing import Iterable, Iterator
#from concurrent.futures import ProcessPoolExecutor
import warnings
from functools import lru_cache
from multiprocessing import get_context
from itertools import pairwise
from heapq import heapify, heappop, heappush

from cs336_basics.bpe.utils import load_vocab_and_merges

_tokenizer = None
def init_worker(config: dict):
    global _tokenizer
    _tokenizer = BPETokenizer(**config)

def worker_encode(batch: tuple[str, ...]) -> tuple[int, ...]:
    ids = []
    for text in batch:
        ids.extend(_tokenizer._encode(text))
    return tuple(ids)

def create_batch(texts: Iterable[str], batch_size: int = 1024*1024) -> Iterator[tuple[str,...]]:
    batch = []
    total_size = 0
    for text in texts:
        if len(batch) > 1 and total_size + len(text) > batch_size:
            yield tuple(batch)
            batch = []
            total_size = 0
        batch.append(text)
        total_size += len(text)       
    if batch:
        yield tuple(batch)


class BPETokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
        pretokenization_pattern: str = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
        cache_size: int = 100_000,
        ) -> None:
        self.config = {
            "vocab": vocab,
            "merges": merges,
            "special_tokens": special_tokens,
            "pretokenization_pattern": pretokenization_pattern,
            "cache_size": cache_size
        }
        self.vocab = vocab
        self.merges = merges
        self.bytes2id = {v: k for k, v in vocab.items()}
        self._byte2id = [self.bytes2id[bytes([b])] for b in range(256)]
        self.ranks = {(self.bytes2id[pair[0]], self.bytes2id[pair[1]]): (i, self.bytes2id[pair[0] + pair[1]]) for i, pair in enumerate(merges)}
        #self.merge_ranks = {(self.bytes2id[pair[0]], self.bytes2id[pair[1]]): (i, self.bytes2id[pair[0] + pair[1]]) for i, pair in enumerate(self.merges)}
        #
        self.pretokenization_pattern = re.compile(pretokenization_pattern)
        self.special_tokens = None
        self.special_pattern = None
        self.sp2id = {}
        self.id2sp = {}
        if special_tokens is not None and len(special_tokens) > 0:
            self.special_tokens = sorted(special_tokens, key=len, reverse=True)
            count = len(self.vocab)
            for token in self.special_tokens:
                token_bytes = token.encode("utf-8")
                if token_bytes in self.bytes2id:
                    self.sp2id[token] = self.bytes2id[token_bytes]
                    self.id2sp[self.bytes2id[token_bytes]] = token
                else:
                    self.sp2id[token] = count
                    self.id2sp[count] = token
                    count += 1
            self.special_pattern = re.compile("|".join(re.escape(token) for token in self.special_tokens))
        self.cache_size = cache_size
        self.bpe = lru_cache(maxsize=cache_size)(self._bpe) if cache_size > 0 else self._bpe
    
    @classmethod
    def from_file(cls,
                  vocab_filepath: str,
                  merges_filepath: str,
                  special_tokens: list[str] | None = None,
                  #pretokenization_pattern: str = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
                  **kwargs
                ) -> "BPETokenizer":
        vocab, merges = load_vocab_and_merges(vocab_path=vocab_filepath, merges_path=merges_filepath)
        return cls(vocab=vocab, merges=merges, special_tokens=special_tokens, **kwargs)

    def _bpe(
            self,
            pretoken: str,
            ) -> tuple[int, ...]:
        if not pretoken:
            return tuple()
        ids = [self._byte2id[b] for b in pretoken.encode("utf-8")]
        n = len(ids)
        prev = list(range(-1, n - 1))
        next = list(range(1, n + 1))
        next[-1] = -1
        heap = []

        def add_pair_to_heap(left: int, right: int):
            if left == -1 or right == -1:
                return
            pair = (ids[left], ids[right])
            if pair in self.ranks:
                rank, merged_id = self.ranks[pair]
                heappush(heap, (rank, left, pair[0], pair[1], merged_id))

        # heap initialization: push all pairs into the heap
        for left in range(n-1):
            add_pair_to_heap(left, left + 1)

        while heap:
            rank, left, a, b, merged_id = heappop(heap)
            right = next[left]

            if left == -1 or right == -1 or ids[left] != a or ids[right] != b:
                continue

            ids[left] = merged_id
            ids[right] = -1

            before, after = prev[left], next[right]
            next[left] = after
            if after!=-1:
                prev[after] = left
                add_pair_to_heap(left, after)

            if before != -1:
                add_pair_to_heap(before, left)

        return tuple(id for id in ids if id != -1)

    def _encode_text(self, text: str) -> Iterator[int]:
        for match in self.pretokenization_pattern.finditer(text):
            yield from self.bpe(match.group(0))

    def _encode(self, text: str) -> Iterator[int]:
        if self.special_tokens is None:
            yield from self._encode_text(text)
        else:
            last_end = 0
            for match in self.special_pattern.finditer(text):
                start, end = match.span()
                normal_text = text[last_end:start]
                if normal_text:
                    yield from self._encode_text(normal_text)
                special_token = match.group(0)
                yield self.sp2id[special_token]
                last_end = end
            remaining_text = text[last_end:]
            if remaining_text:
                yield from self._encode_text(remaining_text)

    def encode(self, text: str) -> list[int]:
        return list(self._encode(text))

    def encode_iterable(
            self, 
            texts: Iterable[str], 
            num_workers: int = 4, 
            batch_size: int = 1024*1024, 
            worker_cache_size: int | None = None,
            mp_method: str = "forkserver",
        ) -> Iterator[int]:
        # sequential processing if num_workers <= 1
        if num_workers <= 1:
            for text in texts:
                yield from self._encode(text)
        else:
            batches = create_batch(texts, batch_size=batch_size)
            ctx = get_context(mp_method)
            config = {
                "vocab": self.vocab,
                "merges": self.merges,
                "special_tokens": self.special_tokens,
                "pretokenization_pattern": self.pretokenization_pattern.pattern,
                "cache_size": max(self.cache_size//num_workers, 10_000) if worker_cache_size is None else worker_cache_size
            }
            with ctx.Pool(processes=num_workers, initializer=init_worker, initargs=(config,)) as pool:
                for ids in pool.imap(worker_encode, batches):
                    yield from ids

    def encode_file(
            self,
            input_path: str,
            output_path: str,
            log_interval_seconds: int = 30,
            **kwargs
        ) -> None:
        with open(output_path, "wb") as out:
            ids = np.empty(100_000, dtype=np.uint16)  # Preallocate space for 10 million IDs
            count = 0
            prev_time, total_tokens = time.time(), 0
            with open(input_path, "r", encoding="utf-8") as file:
                for token_id in self.encode_iterable(file, **kwargs):
                    ids[count] = token_id
                    count += 1
                    if count==len(ids):
                        ids.tofile(out)
                        count = 0

                    total_tokens += 1
                    current_time = time.time()
                    if current_time - prev_time >= log_interval_seconds:
                        print(f"Encoded: {total_tokens} tokens. Averge Throughput: {total_tokens/(current_time-prev_time):.2f} tokens/sec")
                        prev_time = current_time
                if count > 0:
                    ids[:count].tofile(out)

    def decode(self, ids: list[int]) -> str:
        tokens =  []
        buffer: list[bytes] = []
        for token_id in ids:
            if token_id in self.id2sp:
                if buffer:
                    tokens.append(b"".join(buffer).decode("utf-8", errors="replace"))
                    buffer = []
                tokens.append(self.id2sp[token_id])
            elif token_id in self.vocab:
                buffer.append(self.vocab[token_id])
            else:
                warnings.warn(f"ID {token_id} not found in vocabulary or special tokens. Skipping this ID.")
        if buffer:
            tokens.append(b"".join(buffer).decode("utf-8", errors="replace"))
        return "".join(tokens)