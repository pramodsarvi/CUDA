# Sketches (NOT runnable as-is): DALI / nvJPEG, cuTENSOR, nvCOMP

These three libraries have long or fast-changing APIs. Rather than risk wrong signatures, here are the
call sequences and what each step means. **Check the official docs for exact signatures.** Code fragments
below are outlines from memory and are untested.

## DALI (uses nvJPEG inside) -- Python, the easy path
```python
from nvidia.dali import pipeline_def, fn, types
@pipeline_def(batch_size=32, num_threads=4, device_id=0)
def pipe(path):
    jpegs, labels = fn.readers.file(file_root=path, random_shuffle=True)
    imgs = fn.decoders.image(jpegs, device="mixed")      # "mixed" = CPU parses Huffman, GPU does the rest
    imgs = fn.resize(imgs, resize_x=224, resize_y=224)
    imgs = fn.crop_mirror_normalize(imgs, dtype=types.FLOAT, output_layout="CHW",
                                    mean=[0.485*255, 0.456*255, 0.406*255],
                                    std=[0.229*255, 0.224*255, 0.225*255])
    return imgs, labels
p = pipe("/path/to/images"); p.build(); imgs, labels = p.run()
```
Operator names/arguments evolve; confirm in the DALI documentation.

## nvJPEG (C API) -- call order
1. `nvjpegCreateSimple(&handle)`
2. `nvjpegJpegStateCreate(handle, &state)`
3. `nvjpegGetImageInfo(...)` to learn width/height/channels
4. allocate `nvjpegImage_t` device planes (pitch + pointers)
5. `nvjpegDecode(handle, state, jpeg_bytes, length, NVJPEG_OUTPUT_RGBI, &img, stream)`
6. `cudaStreamSynchronize(stream)`; destroy state and handle.
For throughput use the batched / hardware-backend decode APIs (A100/H100 have a hardware JPEG engine).

## cuTENSOR -- call order (2.x style; 1.x differs)
1. `cutensorCreate(&handle)`
2. one `cutensorCreateTensorDescriptor` per tensor: (number of modes, extents, strides, mode labels, data type, alignment)
3. describe contraction `D = alpha * A[modesA] * B[modesB] + beta * C[modesC]` with integer mode labels
   (like einsum letters) via `cutensorCreateContraction`
4. pick algorithm with a plan preference (`cutensorCreatePlanPreference`), ask for workspace size
   (`cutensorEstimateWorkspaceSize`), build plan (`cutensorCreatePlan`)
5. `cutensorContract(handle, plan, &alpha, A, B, &beta, C, D, workspace, wsSize, stream)`
Easiest way to try it: CuPy/PyTorch einsum paths that can route to cuTENSOR.

## nvCOMP -- shape of the workflow
1. Build/choose a compressor (LZ4, Snappy, Zstd, GDeflate, Cascaded, Bitcomp ... availability by version).
2. Provide a *batch* of independent chunks (typically 64 KiB - 1 MiB each) already in GPU memory.
3. Query temp-space size, allocate, launch compress; read compressed sizes back.
4. Decompress is the mirror image. The speed comes from compressing many chunks in parallel,
   so one giant chunk is a misuse. Use the high-level manager classes first; drop to the batched C API for control.
