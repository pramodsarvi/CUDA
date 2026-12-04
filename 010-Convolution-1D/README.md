# 010 – 1D convolution (stencil) with constant memory and halos

Each output is a weighted sum of a neighbourhood: `out[i] = Σ w[k] · in[i+k]`.
Used for smoothing, edge detection, and in neural networks.

```
in :  . . a b [c] d e . .        out[c] = w0·a + w1·b + w2·c + w3·d + w4·e
```

## Two memory tricks
1. **`__constant__` memory** for the filter: every thread reads the same weights,
   so they are cached and broadcast. Set it from the host with `cudaMemcpyToSymbol`.
2. **Shared tile with halo**: neighbouring threads need overlapping inputs.

```
block's tile in shared memory:
 [halo R][ ......... BLOCK elements ......... ][halo R]
   ^ loaded by the first R threads              ^ loaded by the last R threads
```
Outside the array we use 0 (zero padding). This is the 1D version of image blurring;
2D just adds a second loop and a 2D tile.

Run: `nvcc conv1d.cu -o conv1d && ./conv1d`
