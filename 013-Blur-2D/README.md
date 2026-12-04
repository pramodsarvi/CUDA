# 013 – 2D image blur (3×3 box filter)

The 2D version of 010. Each output pixel = average of its 3×3 neighbourhood.

```
input pixels           one output pixel
 a b c
 d [e] f      ->   (a+b+c+d+e+f+g+h+i) / 9
 g h i
```

## Why a shared tile with a halo?
A 16×16 block produces 256 outputs, but needs 18×18 = 324 inputs (a 1-pixel border, the **halo**).
Neighbouring threads share most of those pixels, so we load each one from global memory **once**
instead of 9 times.

```
 +--+----------------+--+
 |  | halo (1 px)    |  |
 +--+----------------+--+
 |  |  16 x 16       |  |   324 loads for 256 outputs
 |  |  block output  |  |   vs 256 x 9 = 2304 without the tile
 +--+----------------+--+
```

## Details worth noticing
- 256 threads must load 324 pixels, so a **loop** (`k += 256`) lets some threads load two.
- Pixels outside the image count as 0, so the edges get darker (a design choice; "clamp to edge" is the common alternative).
- Image size 500×300 is deliberately not a multiple of 16, so edge blocks test the bounds checks.

Run: `nvcc blur.cu -o blur && ./blur`
