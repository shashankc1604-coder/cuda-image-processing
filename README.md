# CUDA Image Processing Project

## Overview
This project demonstrates GPU-accelerated image processing using CUDA.
A custom CUDA kernel applies a blur filter to a large dataset of images.

## Dataset
- 347 JPEG images located in `data/input/`

## GPU Computation
- Custom CUDA kernel (`blurKernel`)
- CUDA memory transfers
- CUDA event timing for performance measurement

## Results
- All images processed successfully on the GPU
- Total GPU kernel execution time: ~35 ms
- Processed images stored in `data/output/`
- Execution log stored in `logs/run_log.txt`

## Build and Run
```bash
make
./image_processor

