#!/usr/bin/env python3
"""
paged_kv_allocator.py -- A minimal PagedAttention-style block allocator (CPU toy).

Run:   python3 paged_kv_allocator.py
Needs: Python 3.8+, stdlib only. UNTESTED here (self-checking asserts included).

IDEA: instead of reserving max_len contiguous KV slots per sequence (wasteful),
split GPU KV memory into fixed-size BLOCKS (e.g. 16 tokens). Each sequence has a
BLOCK TABLE mapping logical block i -> physical block id, exactly like a page
table. Blocks are allocated on demand and freed when the sequence ends.
Prefix sharing = two block tables point at the same physical block (ref-counted).
"""
import random


class BlockAllocator:
    def __init__(self, num_blocks, block_size):
        self.block_size = block_size
        self.free = list(range(num_blocks))
        self.ref = [0] * num_blocks

    def alloc(self):
        if not self.free:
            raise MemoryError("out of KV blocks")   # a real engine would preempt / swap / recompute
        b = self.free.pop()
        self.ref[b] = 1
        return b

    def share(self, b):
        self.ref[b] += 1
        return b

    def release(self, b):
        self.ref[b] -= 1
        assert self.ref[b] >= 0
        if self.ref[b] == 0:
            self.free.append(b)


class Sequence:
    def __init__(self, alloc):
        self.alloc, self.table, self.len = alloc, [], 0

    def append_token(self):
        if self.len % self.alloc.block_size == 0:   # last block full (or none yet)
            self.table.append(self.alloc.alloc())
        self.len += 1

    def fork(self):
        """Share all existing blocks (e.g. same system prompt). Real engines copy-on-write
        the last partial block before writing to it; we omit that for brevity."""
        s = Sequence(self.alloc)
        s.table = [self.alloc.share(b) for b in self.table]
        s.len = self.len
        return s

    def free(self):
        for b in self.table:
            self.alloc.release(b)
        self.table = []


def main():
    BS, NBLOCKS, MAXLEN = 16, 1024, 2048
    cap_tokens = NBLOCKS * BS

    # --- Naive contiguous reservation: every sequence reserves MAXLEN slots up front
    naive_seqs = cap_tokens // MAXLEN
    # --- Paged: allocate on demand for realistic (shorter) actual lengths
    rng = random.Random(0)
    alloc, seqs = BlockAllocator(NBLOCKS, BS), []
    used_tokens = 0
    try:
        while True:
            n = int(rng.lognormvariate(5.5, 0.8))
            n = max(8, min(n, MAXLEN))
            s = Sequence(alloc)
            try:
                for _ in range(n):
                    s.append_token()
            except MemoryError:
                s.free()          # roll back the partially built sequence (else its blocks leak)
                raise
            seqs.append(s)
            used_tokens += n
    except MemoryError:
        pass
    alloc_blocks = NBLOCKS - len(alloc.free)
    print(f"capacity: {cap_tokens} token slots ({NBLOCKS} blocks x {BS})")
    print(f"naive reservation (max_len={MAXLEN}): {naive_seqs} concurrent sequences")
    print(f"paged on-demand                    : {len(seqs)} concurrent sequences (before OOM)")
    print(f"internal fragmentation (paged): {(alloc_blocks*BS-used_tokens)/(alloc_blocks*BS):.1%} of allocated slots "
          f"(<= {BS-1} wasted slots per sequence)")

    # --- prefix sharing demo
    for s in seqs:
        s.free()
    assert len(alloc.free) == NBLOCKS, "leak!"
    base = Sequence(alloc)
    for _ in range(160):
        base.append_token()                      # 160-token shared system prompt = 10 blocks
    forks = [base.fork() for _ in range(50)]
    print(f"\n50 forks of a 160-token prompt use {NBLOCKS-len(alloc.free)} physical blocks "
          f"instead of {51*10} (ref-counted sharing)")
    for f in forks:
        f.free()
    base.free()
    assert len(alloc.free) == NBLOCKS
    print("all blocks returned -> no leaks (asserts passed)")


if __name__ == "__main__":
    main()
