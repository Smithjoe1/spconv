# Patches for CUDA 13 / sm_86 / bf16 / TRELLIS2

## Environment This Was Tested On
- GPU: RTX 3060 (sm_86)
- CUDA 13.0, C++17, Python 3.12, PyTorch 2.10
- ComfyUI with ComfyUI-TRELLIS2

## Why These Patches Exist
TRELLIS2 requires spconv for sparse convolution. The official spconv
release supports CUDA 12.8 and C++14. Running with CUDA 13 and bf16
tensors on sm_86 hardware requires 6 source patches.

## Patches Applied

### 1. `spconv/cppconstants.py` — RTLD_GLOBAL
**Problem:** `ImportError: arg(): could not convert default argument 'workspace: tv::Tensor'`
cumm's pybind11 types must be in the global symbol table before spconv loads.
**Fix:** Added `RTLD_GLOBAL` to dlopen flags.

### 2. `spconv/cppcore.py` — bf16 dtype map
**Problem:** `KeyError` on any bf16 tensor input.
**Fix:** Added `torch.bfloat16: tv.bfloat16` to `_TORCH_DTYPE_TO_TV`.

### 3. `spconv/cppcore.py` — torch.mm dtype cast
**Problem:** dtype mismatch crash in Native algo path.
**Fix:** Added dtype cast for the two `not all_weight_is_krsc` paths.

### 4. `spconv/algo/conv.py` — bf16 → Native algo redirect
**Problem:** C++ GEMM tuner fires unrecoverable assert for bf16 on sm_86.
**Fix:** Redirect bf16 to `ConvAlgo.Native` before tuner is called,
before indice pair generation (which must match the algo).

### 5. `spconv/algo/ops.py` — SPCONV_CPP_GEMM gate
**Problem:** C++ GEMM gate was unconditional, blocking Native path.
**Fix:** Added `and algo != ConvAlgo.Native` to the gate condition.

### 6. `spconv/algo/ops.py` — tune_and_cache fallback
**Problem:** `IndexError` (empty profile) for unsupported dtypes.
**Fix:** Catch `IndexError` and fall back to `torch.mm` scatter-gather
using `indice_pairs` with `index_add_`.

## Build Instructions
See the companion cumm fork first (C++17 migration required).
```bash
# Set env vars
export CUDACXX=/usr/local/cuda/bin/nvcc
export TORCH_CUDA_ARCH_LIST="8.6"
export CFLAGS="-std=c++17"
export CXXFLAGS="-std=c++17"
export CUMM_DISABLE_JIT=1

# Build cumm first, then spconv
cd /path/to/cumm && pip install -e . --no-build-isolation
cd /path/to/spconv && pip install -e . --no-build-isolation
```
