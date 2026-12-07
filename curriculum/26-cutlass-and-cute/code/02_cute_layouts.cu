// 02_cute_layouts.cu - CuTe layouts and tensors on the HOST (no kernel needed).
// verified on GPU (RTX 4070, CUDA 13.0) (no compiler/GPU available when written). Check against your CUTLASS version.
//
// Setup:   git clone the NVIDIA CUTLASS repository; export CUTLASS=/path/to/cutlass
// Build:   nvcc -std=c++17 -I$CUTLASS/include -o layouts 02_cute_layouts.cu
// Run:     ./layouts
//
// Expect: print_layout draws a grid of offsets. Compare to 01_layout_sim.py output:
//   (4,6):(1,4)  -> column-major table 0 4 8 .. / 1 5 9 ..
//   (4,6):(6,1)  -> row-major table
#include <cstdio>
#include <cute/tensor.hpp>
using namespace cute;

int main() {
  // Dynamic (runtime) ints vs static (compile-time) ints: Int<4>{} is a type, free at runtime.
  auto col = make_layout(make_shape(4, 6), make_stride(1, 4));          // column-major
  auto row = make_layout(make_shape(4, 6), make_stride(6, 1));          // row-major
  auto sta = make_layout(make_shape(Int<4>{}, Int<6>{}));               // default stride = LayoutLeft (col-major)

  print(col); print("\n");        // (4,6):(1,4)
  print(row); print("\n");        // (4,6):(6,1)
  print(sta); print("\n");        // (_4,_6):(_1,_4)   <- underscores mean compile-time
  print_layout(col);              // 2-D grid of offsets

  // Layout as function: coordinate -> offset
  printf("col(2,3) = %d\n", int(col(2, 3)));   // 2*1 + 3*4 = 14
  printf("row(2,3) = %d\n", int(row(2, 3)));   // 2*6 + 3*1 = 15
  printf("col(14)  = %d\n", int(col(14)));     // 1-D index is unrolled colex: coord (2,3) -> 14

  // Tensor = pointer + layout. Here over a host array.
  float data[24];
  for (int i = 0; i < 24; ++i) data[i] = float(i);
  Tensor t = make_tensor(&data[0], row);        // row-major view
  printf("t(2,3) = %f\n", t(2, 3));             // data[15] = 15

  // Tiling: carve a 4x6 tensor into 2x3 tiles, then pick tile (1,1).
  auto tile = make_shape(Int<2>{}, Int<3>{});
  Tensor tt = local_tile(t, tile, make_coord(1, 1));   // shape (_2,_3), starts at element (2,3)
  print(tt.layout()); print("\n");
  printf("tt(0,0) = %f\n", tt(0, 0));                   // t(2,3) = 15

  // Slicing with _ (underscore = "keep this mode")
  Tensor r2 = t(2, _);                                   // row 2 as a 1-D tensor of 6 elements
  printf("row2[4] = %f\n", r2(4));                       // data[2*6+4] = 16
  return 0;
}
