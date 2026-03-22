<!--
 Copyright 2021 Yan Yan
 
 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at
 
     http://www.apache.org/licenses/LICENSE-2.0
 
 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
-->

# spconv — CUDA 13 / C++17 / sm_86 / bf16 Fork

This is a fork of [traveller59/spconv](https://github.com/traveller59/spconv) with patches to support:

- **CUDA 13.0** (official release supports up to CUDA 12.8)
- **C++17** (CUDA 13 mandates C++17 minimum; official build uses C++14)
- **sm_86** — RTX 30xx GPUs (3060, 3070, 3080, 3090)
- **bfloat16 (bf16)** inference, required by TRELLIS2 and similar models
- Use as the sparse conv backend for **TRELLIS2 in ComfyUI**

Pre-built wheels are attached to the [Releases](../../releases) page.

---

## Tested Environment

| Component | Version |
|-----------|---------|
| GPU | RTX 3060 (sm_86) |
| CUDA | 13.0 |
| C++ Standard | C++17 |
| Python | 3.12 |
| PyTorch | 2.10 |
| OS | Ubuntu 24 |

---

## Quick Install — Pre-built Wheel

If your environment matches the tested environment above, just install the wheels directly.
You need both **cumm** (dependency) and **spconv**:

```bash
# 1. Install cumm first (required dependency, also patched for CUDA 13)
pip install https://github.com/Smithjoe1/cumm/releases/download/v0.8.2-cuda13-sm86/cumm-0.8.2-cp312-cp312-linux_x86_64.whl

# 2. Install spconv
pip install https://github.com/Smithjoe1/spconv/releases/download/v2.x-cuda13-sm86/spconv-2.3.8-cp312-cp312-linux_x86_64.whl

# 3. Verify
python -c "import spconv; print(spconv.__version__)"
```

> **Note:** These wheels are built for Python 3.12, CUDA 13.0, Linux x86_64 only.
> For other configurations you must build from source (see below).

---

## Why These Patches Were Needed

### The Problem

Running TRELLIS2 on an RTX 3060 with CUDA 13.0 requires spconv as the sparse
convolution backend. The official spconv release fails in three distinct ways:

**1. C++ standard mismatch**
CUDA 13.0 requires C++17 as the minimum standard. The official spconv build
system specifies C++14 throughout, causing compilation failures.

**2. Missing bf16 support**
TRELLIS2 runs inference in bfloat16. spconv had no dtype mapping for
`torch.bfloat16`, causing a `KeyError` on any bf16 tensor. Additionally,
the C++ GEMM tuner fires an unrecoverable assertion (not a catchable Python
exception) when asked to tune for bf16 on sm_86, for which no compiled kernel
exists in the official build.

**3. RTLD_GLOBAL import failure**
When Python loads `spconv.core_cc`, it needs cumm's pybind11 types already
registered in the global symbol table. Without `RTLD_GLOBAL`, you get:
```
ImportError: arg(): could not convert default argument 'workspace: tv::Tensor'
```

---

## Patches Applied

Six patches were required. All changes are minimal and surgical — no
architectural changes, no new dependencies.

---

### Patch 1 — `spconv/cppconstants.py` — RTLD_GLOBAL

**Problem:**
```
ImportError: arg(): could not convert default argument 'workspace: tv::Tensor'
```
cumm's pybind11 types must be registered in the global dynamic linker symbol
table before spconv's extension module loads. Without `RTLD_GLOBAL`, the types
are in a private namespace and pybind11 cannot match them across module boundaries.

**Fix:** Add `RTLD_GLOBAL` to the `dlopen` flags when loading `spconv.core_cc`.

---

### Patch 2 — `spconv/cppcore.py` — bf16 dtype map

**Problem:**
```python
KeyError: torch.bfloat16
```
Any operation involving a bf16 tensor would crash because `torch.bfloat16`
was absent from `_TORCH_DTYPE_TO_TV`, the dict that maps PyTorch dtypes to
cumm's internal type system.

**Fix:** Added `torch.bfloat16: tv.bfloat16` to `_TORCH_DTYPE_TO_TV`.

---

### Patch 3 — `spconv/cppcore.py` — torch.mm dtype cast in Native algo path

**Problem:**
The Native algorithm path calls `torch.mm(features, filters)` directly.
Both tensors must have identical dtype. Two code paths in the
`not all_weight_is_krsc` branch were missing the dtype cast, causing:
```
RuntimeError: expected scalar type Half but found BFloat16
```

**Fix:** Added explicit `.to(dtype)` cast for features and filters in
the two affected `not all_weight_is_krsc` branches.

---

### Patch 4 — `spconv/algo/conv.py` — bf16 → Native algo redirect

**Problem:**
The C++ GEMM tuner (`ConvTunerSimple`, `GemmTunerSimple`) fires a hard C++
`assert()` — not a catchable Python exception — when asked to profile bf16
on sm_86, because no compiled kernel exists for that dtype/arch combination.
This crashes the entire process with no useful error message.

**Fix:** Intercept **before** the tuner is called. At the algo selection point
(before indice pair generation, which must match the algo), redirect any bf16
input to `ConvAlgo.Native`. This completely bypasses the C++ tuner for bf16
and falls through to the Python `torch.mm` implementation in Patch 3.

The intercept must happen before indice pair generation because the indice
pairs are format-specific — changing algo after generating them produces
incorrect results.

---

### Patch 5 — `spconv/algo/ops.py` — SPCONV_CPP_GEMM gate

**Problem:**
The C++ GEMM gate was unconditional:
```python
if SPCONV_CPP_GEMM:
    # always took this branch, even for Native algo
```
This blocked the Native/bf16 path from reaching the Python `torch.mm`
fallback even after Patch 4 set the algo correctly.

**Fix:** Added `and algo != ConvAlgo.Native` to the gate condition so the
Native algo always falls through to the Python implementation.

---

### Patch 6 — `spconv/algo/ops.py` — tune_and_cache IndexError fallback

**Problem:**
For dtypes where the profile list is empty, `tune_and_cache` raises
`IndexError: list index out of range`. This is not caught anywhere and
crashes inference.

**Fix:** Wrap `tune_and_cache` in a try/except for `IndexError`. On failure,
fall back to a `torch.mm` scatter-gather loop using `indice_pairs` directly
with `index_add_`. This is functionally equivalent for the supported cases
and numerically correct.

---

## Build From Source

### Prerequisites

You must build the patched **cumm** first — see the companion fork at
[Smithjoe1/cumm](https://github.com/Smithjoe1/cumm).

```bash
# Required system packages
sudo apt install -y build-essential cmake ninja-build git

# Verify CUDA 13 is available
nvcc --version   # should show 13.x

# Verify PyTorch sees the GPU
python -c "import torch; print(torch.cuda.get_device_capability())"
# Should print (8, 6) for RTX 30xx
```

### Step 1 — Build and install cumm

```bash
git clone https://github.com/Smithjoe1/cumm.git
cd cumm

export CUDACXX=/usr/local/cuda/bin/nvcc
export TORCH_CUDA_ARCH_LIST="8.6"
export CFLAGS="-std=c++17"
export CXXFLAGS="-std=c++17"
export CUMM_DISABLE_JIT=1

pip install -e . --no-build-isolation
cd ..
```

### Step 2 — Build and install spconv

```bash
git clone https://github.com/Smithjoe1/spconv.git
cd spconv

# These must all be set — do not skip any
export CUDACXX=/usr/local/cuda/bin/nvcc
export TORCH_CUDA_ARCH_LIST="8.6"
export CFLAGS="-std=c++17"
export CXXFLAGS="-std=c++17"
export CUMM_DISABLE_JIT=1
export SPCONV_DISABLE_JIT=1

pip install -e . --no-build-isolation
```

### Step 3 — Build wheel files (optional, for distribution)

```bash
# In the spconv directory
pip install build
python -m build --wheel --no-isolation

# Wheel will be in dist/
ls dist/
# spconv-2.3.8-cp312-cp312-linux_x86_64.whl
```

### Step 4 — Verify the installation

```bash
python - <<'EOF'
import torch
import spconv.pytorch as spconv

# Create a simple sparse tensor and run a SubMConv3d in bf16
# (this is the exact operation TRELLIS2 uses)
device = torch.device('cuda:0')
n = 1000
coords = torch.cat([
    torch.zeros(n, 1, dtype=torch.int32),
    torch.randint(0, 32, (n, 3), dtype=torch.int32)
], dim=1).to(device)
feats = torch.randn(n, 32, device=device, dtype=torch.bfloat16)

sp = spconv.SparseConvTensor(feats, coords, [32, 32, 32], batch_size=1)
conv = spconv.SubMConv3d(32, 32, 3, padding=1, bias=False).to(device).to(torch.bfloat16)

with torch.no_grad():
    out = conv(sp)

print(f"Input  feats: {sp.features.shape}  dtype={sp.features.dtype}")
print(f"Output feats: {out.features.shape}  dtype={out.features.dtype}")
print(f"Output norm:  {out.features.float().norm():.4f}  (must be > 0)")
assert out.features.float().norm() > 0, "DEAD OUTPUT — patches not working"
print("OK — spconv bf16 SubMConv3d working correctly on sm_86 / CUDA 13")
EOF
```

---

## Architecture Support

To build for a different GPU, change `TORCH_CUDA_ARCH_LIST`:

| GPU Family | Arch | TORCH_CUDA_ARCH_LIST |
|------------|------|----------------------|
| RTX 30xx | sm_86 | `"8.6"` |
| RTX 40xx | sm_89 | `"8.9"` |
| RTX 20xx | sm_75 | `"7.5"` |
| A100 | sm_80 | `"8.0"` |

> sm_89 (RTX 40xx) may also need these patches — the bf16 kernel availability
> situation is similar. Not tested but likely to work.

---

## Relation to TRELLIS2 / ComfyUI

These patches were developed specifically to run
[TRELLIS2](https://github.com/microsoft/TRELLIS) via the
[ComfyUI-TRELLIS2](https://github.com/ComfyUI-TRELLIS2) custom node
on consumer RTX 30xx hardware.

TRELLIS2 also requires a key-remapping fix in the model loader because
its VAE checkpoints were saved with the flex_gemm backend's flat parameter
naming, which differs from spconv's `SparseConv3d` wrapper naming.
See [Smithjoe1/TRELLIS2](https://github.com/Smithjoe1/TRELLIS2) and
[Smithjoe1/ComfyUI-TRELLIS2](https://github.com/Smithjoe1/ComfyUI-TRELLIS2)
for those fixes.

---

## Original README

The original spconv README follows below.

---

[pypi-ver-cpu]: https://img.shields.io/pypi/v/spconv
[pypi-ver-114]: https://img.shields.io/pypi/v/spconv-cu114
[pypi-ver-111]: https://img.shields.io/pypi/v/spconv-cu111
[pypi-ver-117]: https://img.shields.io/pypi/v/spconv-cu117
[pypi-ver-116]: https://img.shields.io/pypi/v/spconv-cu116
[pypi-ver-118]: https://img.shields.io/pypi/v/spconv-cu118

[pypi-ver-113]: https://img.shields.io/pypi/v/spconv-cu113
[pypi-ver-120]: https://img.shields.io/pypi/v/spconv-cu120
[pypi-ver-102]: https://img.shields.io/pypi/v/spconv-cu102

[pypi-url-102]: https://pypi.org/project/spconv-cu102/
[pypi-download-102]: https://img.shields.io/pypi/dm/spconv-cu102
[pypi-url-111]: https://pypi.org/project/spconv-cu111/
[pypi-download-111]: https://img.shields.io/pypi/dm/spconv-cu111
[pypi-url-113]: https://pypi.org/project/spconv-cu113/
[pypi-download-113]: https://img.shields.io/pypi/dm/spconv-cu113
[pypi-url-114]: https://pypi.org/project/spconv-cu114/
[pypi-download-114]: https://img.shields.io/pypi/dm/spconv-cu114
[pypi-url-117]: https://pypi.org/project/spconv-cu117/
[pypi-download-117]: https://img.shields.io/pypi/dm/spconv-cu117
[pypi-url-120]: https://pypi.org/project/spconv-cu120/
[pypi-download-120]: https://img.shields.io/pypi/dm/spconv-cu120
[pypi-url-cpu]: https://pypi.org/project/spconv/
[pypi-download-cpu]: https://img.shields.io/pypi/dm/spconv
[pypi-url-118]: https://pypi.org/project/spconv-cu118/
[pypi-download-118]: https://img.shields.io/pypi/dm/spconv-cu118

[pypi-url-116]: https://pypi.org/project/spconv-cu116/
[pypi-download-116]: https://img.shields.io/pypi/dm/spconv-cu116

# SpConv: Spatially Sparse Convolution Library
[![Build Status](https://github.com/traveller59/spconv/workflows/build/badge.svg)](https://github.com/traveller59/spconv/actions?query=workflow%3Abuild) 
![pypi versions](https://img.shields.io/pypi/pyversions/spconv-cu117)


|                | PyPI   | Install  |Downloads  |
| -------------- |:---------------------:| ---------------------:| ---------------------:| 
| CPU (Linux Only) | [![PyPI Version][pypi-ver-cpu]][pypi-url-cpu] | ```pip install spconv``` | [![pypi monthly download][pypi-download-cpu]][pypi-url-cpu] | 
| CUDA 10.2 | [![PyPI Version][pypi-ver-102]][pypi-url-102] | ```pip install spconv-cu102```| [![pypi monthly download][pypi-download-102]][pypi-url-102]| 
| CUDA 11.3 | [![PyPI Version][pypi-ver-113]][pypi-url-113] | ```pip install spconv-cu113```| [![pypi monthly download][pypi-download-113]][pypi-url-113]| 
| CUDA 11.4 | [![PyPI Version][pypi-ver-114]][pypi-url-114] | ```pip install spconv-cu114```| [![pypi monthly download][pypi-download-114]][pypi-url-114]|
| CUDA 11.6 | [![PyPI Version][pypi-ver-116]][pypi-url-116] | ```pip install spconv-cu116```| [![pypi monthly download][pypi-download-116]][pypi-url-116]|
| CUDA 11.7 | [![PyPI Version][pypi-ver-117]][pypi-url-117] | ```pip install spconv-cu117```| [![pypi monthly download][pypi-download-117]][pypi-url-117]| 
| CUDA 11.8 | [![PyPI Version][pypi-ver-118]][pypi-url-118] | ```pip install spconv-cu118```| [![pypi monthly download][pypi-download-118]][pypi-url-118]| 
| CUDA 12.0 | [![PyPI Version][pypi-ver-120]][pypi-url-120] | ```pip install spconv-cu120```| [![pypi monthly download][pypi-download-120]][pypi-url-120]| 
| CUDA 13.0 | | ```pip install ./spconv-2.3.8-cp312-cp312-linux_x86_64.whl ``| | 


```CUDA13.0```
Updated SPCONV to compile for CUDA13.0
Fixed a few bugs that were causing issues with Trellis2. 

The TRELLIS2 SC-VAE checkpoints were trained and saved with flex_gemm's flat conv layout, but spconv wraps every sparse conv in a SparseConv3d(self.conv=...) container — causing a systematic key mismatch that silently zero-initializes all conv weights, killing every upsampling transition in the decoder and producing a scattered point-cloud mesh instead of a solid surface.
See fork of Trellis2 or ComfyUI-TRELLIS2 with additional patches for SparseConv3d loader.
Also fixed BF16 type error.


```spconv``` is a project that provide heavily-optimized sparse convolution implementation with tensor core support. check [benchmark](docs/BENCHMARK.md) to see how fast spconv 2.x runs.

[Spconv 1.x code](https://github.com/traveller59/spconv/tree/v1.2.1). We won't provide any support for spconv 1.x since it's deprecated. use spconv 2.x if possible. <!--remove this message in spconv 2.2-->

Check [spconv 2.x algorithm introduction](docs/spconv2_algo.pdf) to understand sparse convolution algorithm in spconv 2.x!

## WARNING

Use spconv >= cu114 if possible. cuda 11.4 can compile greatly faster kernel in some situation.

Update Spconv: you **MUST UNINSTALL** all spconv/cumm/spconv-cuxxx/cumm-cuxxx first, use ```pip list | grep spconv``` and ```pip list | grep cumm``` to check all installed package. then use pip to install new spconv.

## NEWS

* spconv 2.3: int8 quantization support. see docs and examples for more details.

* spconv 2.2: ampere feature support (by [EvernightAurora](https://github.com/EvernightAurora)), pure c++ code generation, nvrtc, drop python 3.6

## Spconv 2.2 vs Spconv 2.1

* faster fp16 conv kernels (~5-30%) in ampere GPUs (tested in RTX 3090)
* greatly faster int8 conv kernels (~1.2x-2.7x) in ampere GPUs (tested in RTX 3090)
* drop python 3.6 support
* nvrtc support: kernel in old GPUs will be compiled in runtime.
* [libspconv](docs/PURE_CPP_BUILD.md): pure c++ build of all spconv ops. see [example](example/libspconv/run_build.sh)
* tf32 kernels, faster fp32 training, disabled by default. set ```import spconv as spconv_core; spconv_core.constants.SPCONV_ALLOW_TF32 = True``` to enable them.
* all weights are KRSC layout, some old model can't be loaded anymore.


## Spconv 2.1 vs Spconv 1.x

* spconv now can be installed by **pip**. see install section in readme for more details. Users don't need to build manually anymore!
* Microsoft Windows support (only windows 10 has been tested).
* fp32 (not tf32) training/inference speed is increased (+50~80%)
* fp16 training/inference speed is greatly increased when your layer support tensor core (channel size must be multiple of 8).
* int8 op is ready, but we still need some time to figure out how to run int8 in pytorch.
* [doesn't depend on pytorch binary](docs/FAQ.md#What-does-no-dependency-on-pytorch-mean), but you may need at least pytorch >= 1.5.0 to run spconv 2.x.
* since spconv 2.x doesn't depend on pytorch binary (never in future), it's impossible to support torch.jit/libtorch inference.

## Usage

Firstly you need to use ```import spconv.pytorch as spconv``` in spconv 2.x.

Then see [this](docs/USAGE.md).

Don't forget to check [performance guide](docs/PERFORMANCE_GUIDE.md).

### Common Solution for Some Bugs

see [common problems](docs/COMMON_PROBLEMS.md).

## Install

You need to install python >= 3.7 first to use spconv 2.x.

You need to install CUDA toolkit first before using prebuilt binaries or build from source.

You need at least CUDA 11.0 to build and run spconv 2.x. We won't offer any support for CUDA < 11.0.

### Prebuilt

We offer python 3.7-3.11 and cuda 10.2/11.3/11.4/11.7/12.0 prebuilt binaries for linux (manylinux).

We offer python 3.7-3.11 and cuda 10.2/11.4/11.7/12.0 prebuilt binaries for windows 10/11.

For Linux users, you need to install pip >= 20.3 first to install prebuilt.

**WARNING**: spconv-cu117 may require CUDA Driver >= 515.

```pip install spconv``` for CPU only (**Linux Only**). you should only use this for debug usage, the performance isn't optimized due to manylinux limit (no omp support).

```pip install spconv-cu102``` for CUDA 10.2

```pip install spconv-cu113``` for CUDA 11.3 (**Linux Only**)

```pip install spconv-cu114``` for CUDA 11.4

```pip install spconv-cu117``` for CUDA 11.7

```pip install spconv-cu120``` for CUDA 12.0

**NOTE** It's safe to have different **minor** cuda version between system and conda (pytorch) in **CUDA >= 11.0** because of [CUDA Minor Version Compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/#minor-version-compatibility). For example, you can use spconv-cu114 with anaconda version of pytorch cuda 11.1 in a OS with CUDA 11.2 installed.

**NOTE** In Linux, you can install spconv-cuxxx without install CUDA to system! only suitable NVIDIA driver is required. for CUDA 11, we need driver >= 450.82. You may need newer driver if you use newer CUDA. for cuda 11.8, you need to have driver >= 520 installed.

#### Prebuilt GPU Support Matrix

See [this page](https://arnon.dk/matching-sm-architectures-arch-and-gencode-for-various-nvidia-cards/) to check supported GPU names by arch.

If you use a GPU architecture that isn't compiled in prebuilt, spconv will use NVRTC to compile a slightly slower kernel.

| CUDA version | GPU Arch List  |
| -------------- |:---------------------:|
| 11.1~11.7       | 52,60,61,70,75,80,86     | 
| 11.8+       | 60,70,75,80,86,89,90     | 

### Build from source for development (JIT, recommend)

The c++ code will be built automatically when you change c++ code in project.

For NVIDIA Embedded Platforms, you need to specify cuda arch before build: ```export CUMM_CUDA_ARCH_LIST="7.2"``` for xavier, ```export CUMM_CUDA_ARCH_LIST="6.2"``` for TX2, ```export CUMM_CUDA_ARCH_LIST="8.7"``` for orin.

You need to remove ```cumm``` in ```requires``` section in pyproject.toml after install editable ```cumm``` and before install spconv due to pyproject limit (can't find editable installed ```cumm```).

You need to ensure ```pip list | grep spconv``` and ```pip list | grep cumm``` show nothing before install editable spconv/cumm.

#### Linux

0. uninstall spconv and cumm installed by pip
1. install build-essential, install CUDA
2. ```git clone https://github.com/FindDefinition/cumm```, ```cd ./cumm```, ```pip install -e .```
3. ```git clone https://github.com/traveller59/spconv```, ```cd ./spconv```, ```pip install -e .```
4. in python, ```import spconv``` and wait for build finish.

#### Windows
0. uninstall spconv and cumm installed by pip
1. install visual studio 2019 or newer. make sure C++ development component is installed. install CUDA
2. set [powershell script execution policy](https://docs.microsoft.com/en-us/powershell/module/microsoft.powershell.core/about/about_execution_policies?view=powershell-7.1)
3. start a new powershell, run ```tools/msvc_setup.ps1```
4. ```git clone https://github.com/FindDefinition/cumm```, ```cd ./cumm```, ```pip install -e .```
5. ```git clone https://github.com/traveller59/spconv```, ```cd ./spconv```, ```pip install -e .```
6. in python, ```import spconv``` and wait for build finish.

### Build wheel from source (not recommend, this is done in CI.)

You need to rebuild ```cumm``` first if you are build along a CUDA version that not provided in prebuilts.

#### Linux

1. install build-essential, install CUDA
2. run ```export SPCONV_DISABLE_JIT="1"```
3. run ```pip install pccm cumm wheel```
4. run ```python setup.py bdist_wheel```+```pip install dists/xxx.whl```

#### Windows

1. install visual studio 2019 or newer. make sure C++ development component is installed. install CUDA
2. set [powershell script execution policy](https://docs.microsoft.com/en-us/powershell/module/microsoft.powershell.core/about/about_execution_policies?view=powershell-7.1)
3. start a new powershell, run ```tools/msvc_setup.ps1```
4. run ```$Env:SPCONV_DISABLE_JIT = "1"```
5. run ```pip install pccm cumm wheel```
6. run ```python setup.py bdist_wheel```+```pip install dists/xxx.whl```

## Citation

If you find this project useful in your research, please consider cite:

```latex
@misc{spconv2022,
    title={Spconv: Spatially Sparse Convolution Library},
    author={Spconv Contributors},
    howpublished = {\url{https://github.com/traveller59/spconv}},
    year={2022}
}
```
## Contributers

* [EvernightAurora](https://github.com/EvernightAurora): add ampere feature.

## Note

The work is done when the author is an employee at [Tusimple](https://www.tusimple.com/).

## LICENSE

Apache 2.0
