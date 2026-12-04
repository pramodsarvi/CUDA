# 004 – Reduction (summing an array)

**Problem:** add up N numbers. Unlike vector add, threads must *cooperate*.

## Idea: a tree inside each block

```
 shared memory (one block of 8 threads)
 [ 1 ][ 2 ][ 3 ][ 4 ][ 5 ][ 6 ][ 7 ][ 8 ]
   |    |    |    |
   +----+----+----+---- stride 4: thread t adds element t+4
 [ 6 ][ 8 ][10 ][12 ]
   |    |
   +----+-------------- stride 2
 [16 ][20 ]
   |
   +------------------- stride 1
 [ 36 ]  -> thread 0 writes block's partial sum
```

Each level needs `__syncthreads()` so nobody reads a value before it is written.

Then each block's partial sum is combined with `atomicAdd` into one result.

## New keywords
| Keyword | Meaning |
|---|---|
| `__shared__` | fast memory shared by threads of ONE block |
| `__syncthreads()` | barrier: wait for every thread in the block |
| `atomicAdd` | safe add when many threads write the same address |

## Build & run
```
nvcc reduce.cu -o reduce && ./reduce
```
