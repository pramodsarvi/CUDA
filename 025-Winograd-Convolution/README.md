# 025 - Winograd F(2x2, 3x3) Convolution

CNN-style 3x3 convolution (cross-correlation, valid padding, stride 1), computed directly and with Winograd's minimal filtering algorithm F(2x2, 3x3):

```
Y = A^T [ (G g G^T) ⊙ (B^T d B) ] A

B^T = [1  0 -1  0]    G = [ 1    0    0 ]    A^T = [1 1  1  0]
      [0  1  1  0]        [1/2  1/2  1/2]          [0 1 -1 -1]
      [0 -1  1  0]        [1/2 -1/2  1/2]
      [0  1  0 -1]        [ 0    0    1 ]
```
Each 2x2 output tile comes from a 4x4 input tile `d`, and neighbouring input tiles overlap by 2.
The element-wise product needs **16 multiplies instead of 2*2*9 = 36** (2.25x fewer).
The transforms use only additions and multiplication by 1/2.

## Variants
- **Single channel**, 4098x4098 input producing a 4096x4096 output:
  - `direct1`: one thread per output, 9 taps from global, `__constant__` weights.
  - `wino1`: one thread per 2x2 tile. The block stages a 34x34 patch in shared memory, each thread transforms its 4x4 window in registers, and `U` lives in `__constant__ c_U[16]`.
- **Multi channel**, C = K = 64 with a 128x128 output:
  - `directC`: one thread per output, loops over c and the 9 taps.
  - `filter_tfC`: precomputes `U[k][c] = G g G^T` once.
  - `winoC`: one block covers 8x8 tiles and 4 output channels. For each input channel it loads an 18x18 patch into shared memory, transforms each 4x4 tile once into `Vs` (shared by the 4 output channels), and accumulates `M += U ⊙ V` in registers. The inverse transform runs once, after all channels.

## Data movement
HBM -> shared (input patch) -> registers (d, V) -> shared (Vs, so all output channels can reuse it) -> registers (M accumulator) -> HBM (2x2 outputs).
The filter goes HBM -> filter-transform kernel -> U (HBM / constant memory).

## Build / run
```
nvcc -O2 -std=c++17 -arch=native -o winograd winograd.cu
./winograd
```

## Expected output (RTX 4070 Laptop, CUDA 13.0)
```
Single channel 4098x4098 input, 3x3 filter -> 4096x4096 output
PASS direct 1ch             max|gpu-cpu| = 7.15e-07
  direct     0.664 ms    202.4 GB/s    455.1 GFLOP/s (direct-equivalent)
PASS winograd 1ch           max|gpu-cpu| = 7.15e-07
  winograd   0.655 ms    204.9 GB/s    460.8 GFLOP/s (direct-equivalent)
Multi channel C=64 -> K=64, 128x128 output
PASS direct C=64,K=64       max|gpu-cpu| = 8.11e-06
  direct     1.341 ms    900.8 GFLOP/s
  filter transform (precomputed once)   0.007 ms
PASS winograd C=64,K=64     max|gpu-cpu| = 3.10e-06
  winograd   0.863 ms   1399.0 GFLOP/s (direct-equivalent; 2.25x fewer multiplies)
ALL PASS
```
The single-channel case is memory-bound, so both kernels run at about 200 GB/s and finish in about the same time.
With 64 channels the saved multiplies show up as time: Winograd is 1.55x faster than direct.
