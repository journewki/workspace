# PyTorchSim Environment Setup Guide

Setup steps to run PyTorchSim tests (e.g. `tests/Llama/test_llama.py`) on the Docker container.

---

## Step 1: Upgrade PyTorch to 2.8

```bash
pip install torch==2.8.0
```

The `develop` branch requires PyTorch 2.8+ APIs (`CachingHostAllocator`, new `DeviceGuardImplInterface` methods, etc.).

---

## Step 2: Install CUDA Development Toolkit

PyTorch's CMake config requires `nvcc` and CUDA headers even though PyTorchSimDevice doesn't use CUDA directly.

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
dpkg -i cuda-keyring_1.1-1_all.deb
apt-get update
apt-get install -y cuda-nvcc-12-1 cuda-cudart-dev-12-1 cuda-nvtx-12-1 libcublas-dev-12-1
```

---

## Step 3: Build TOGSim

```bash
cd /workspace/PyTorchSim/TOGSim
mkdir -p build && cd build
conan install .. --build=missing
cmake ..
make -j$(nproc)
```

**Note:** If the build fails on `Dram.cc` with a `Ramulator2` constructor mismatch (8 args vs 6), remove the extra `_req_size` and `config.dram_freq_mhz` arguments from the `std::make_unique<Ramulator2>(...)` call in `TOGSim/src/Dram.cc`.

---

## Step 4: Install PyTorchSimDevice

```bash
export PATH=/usr/local/cuda-12.1/bin:$PATH
export CUDA_HOME=/usr/local/cuda-12.1
export TORCH_CUDA_ARCH_LIST="3.5;5.0;8.0;8.6;8.9;9.0"

cd /workspace/PyTorchSim/PyTorchSimDevice
pip install --no-build-isolation -e .
```

`--no-build-isolation` is required so the build uses the system PyTorch. `TORCH_CUDA_ARCH_LIST` prevents CMake from auto-detecting unsupported arch `9.0a`.

---

## Step 5: Run Tests

```bash
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export PYTORCHSIM_ROOT_PATH=/workspace/PyTorchSim

python tests/Llama/test_llama.py
```

- `LD_PRELOAD` — fixes `GLIBCXX_3.4.30 not found` (conda ships older libstdc++)
- `TORCH_DEVICE_BACKEND_AUTOLOAD=0` — avoids circular import when `torch_openreg` auto-loads during `import torch`
- Test files must `import torch_openreg` before using `torch.device("npu:0")`

---

## All Exports (add to `~/.bashrc`)

```bash
export PYTORCHSIM_ROOT_PATH=/workspace/PyTorchSim
export PATH=/usr/local/cuda-12.1/bin:$PATH
export CUDA_HOME=/usr/local/cuda-12.1
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export TORCH_CUDA_ARCH_LIST="3.5;5.0;8.0;8.6;8.9;9.0"
```
