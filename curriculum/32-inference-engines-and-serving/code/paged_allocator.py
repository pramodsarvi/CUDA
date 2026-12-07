#!/usr/bin/env python3
"""Toy PagedAttention-style block manager with hash-based prefix caching.
Run:  python3 paged_allocator.py      (self-test with asserts)
Concepts: fixed-size blocks, per-sequence block table, refcounts, hash chain
(block hash depends on parent hash + its tokens), LRU eviction of unreferenced blocks.
"""
from collections import OrderedDict

class BlockManager:
    def __init__(self, num_blocks, block_size=4):
        self.bs = block_size
        self.free = list(range(num_blocks))        # never-used or evicted blocks
        self.ref = [0] * num_blocks
        self.hash_of = {}                          # block id -> hash (full blocks only)
        self.cache = {}                            # hash -> block id
        self.lru = OrderedDict()                   # cached blocks with ref==0, oldest first
        self.hits = 0; self.misses = 0

    def _take_block(self):
        if self.free:
            return self.free.pop()
        if self.lru:                               # evict least recently used cached block
            b, _ = self.lru.popitem(last=False)
            del self.cache[self.hash_of.pop(b)]
            return b
        raise MemoryError("out of KV blocks -> scheduler must preempt/queue")

    def allocate(self, tokens):
        """Return block table for a prompt; reuses cached full-block prefixes."""
        table, parent = [], 0
        for i in range(0, len(tokens), self.bs):
            chunk = tuple(tokens[i:i + self.bs])
            if len(chunk) == self.bs:              # only FULL blocks are shareable
                h = hash((parent, chunk))
                if h in self.cache:
                    b = self.cache[h]; self.hits += 1
                    self.lru.pop(b, None)          # in use again
                    self.ref[b] += 1; table.append(b); parent = h; continue
                self.misses += 1
                b = self._take_block(); self.ref[b] = 1
                self.hash_of[b] = h; self.cache[h] = b; parent = h
            else:                                  # partial tail block: private, uncached
                b = self._take_block(); self.ref[b] = 1
            table.append(b)
        return table

    def release(self, table):
        for b in table:
            self.ref[b] -= 1
            if self.ref[b] == 0:
                if b in self.hash_of: self.lru[b] = True   # keep for future hits
                else: self.free.append(b)

if __name__ == "__main__":
    m = BlockManager(num_blocks=8, block_size=4)
    sys_prompt = list(range(100, 112))                 # 12 tokens = 3 full blocks
    a = m.allocate(sys_prompt + [1, 2, 3, 4, 5])       # 3 shared + 1 full + 1 partial
    b = m.allocate(sys_prompt + [9, 9, 9])             # should reuse the 3 shared blocks
    assert a[:3] == b[:3], "prefix blocks must be shared"
    assert m.ref[a[0]] == 2
    print("tables:", a, b, "hits:", m.hits, "misses:", m.misses)
    m.release(a); m.release(b)
    c = m.allocate(sys_prompt)                         # still cached after both finished
    assert c == a[:3]
    print("OK: prefix reuse after release works; free blocks:", len(m.free), "lru:", len(m.lru))
