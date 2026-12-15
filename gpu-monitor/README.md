# GPU Observability Monitor

A one-stop view of every NVIDIA GPU on the machine: which processes are on each card, where the framebuffer went, and — when a process is started with the CUPTI probe — its live allocations and recent kernels.

Every number comes from a CUDA, NVML, or CUPTI call, or is labeled as calculated. The program does not invent SM activity, resident warps, or a count of CUDA cores that are busy.

## One-stop page

```bash
mkdir -p build && cd build && cmake .. && make -j$(nproc)
./gpuobs_collect                  # writes /tmp/gpuobs.snapshot.json
# elsewhere:
python3 -m venv ../api/.venv && ../api/.venv/bin/pip install -r ../api/requirements.txt
cd ../api && .venv/bin/python server.py   # http://localhost:8200
```

The page lists every ready model from `model-server/models.yaml`. Pick a GPU on the model card and hit Deploy (`POST /api/models/{id}/deploy`). A strip of GPUs at the top shows fill; click one for that card's process / kernel split.

Deployed models move through **loading → active / inactive → unloading**. A model stays **loading** until a real serve request returns HTTP 200 (TTS `POST /v1/audio/speech`, LLM chat, or STT transcription) — `/health` alone is not enough. After that, **active** means the GPU is busy and **inactive** means it is idle. Cards also show continuous `nvidia-smi` insights (temp, power, util, clocks) plus CUPTI rows when the probe is attached.

Kernel and per-allocation rows appear only for processes started with the probe:

```bash
CUDA_INJECTION64_PATH=$PWD/build/libgpuobs_inject.so \
GPUOBS_SINK=/tmp/gpuobs.sock \
./build/gpu_monitor
```

`gpuobs_collect` joins those probe reports by pid. A process already running without the library still shows on the card via NVML; its kernel table stays empty until it is restarted with the probe.

The C collector never names a model. Model ids and the load button live in `api/config.py` (reads `model-server/models.yaml`) and `api/launcher.py`.

## Requirements

- Linux
- An NVIDIA GPU and a current NVIDIA driver (`libnvidia-ml.so.1` comes from the driver)
- CUDA Toolkit (provides `nvcc`, `cuda_runtime.h`, `nvml.h`, and `libcudart`)
- CMake 3.18 or newer
- g++ with C++17

On a machine using NVIDIA's Ubuntu CUDA repository, the toolkit packages look like:

```bash
sudo apt-get install build-essential cmake cuda-nvcc-12-9 cuda-cudart-dev-12-9
```

The driver package that provides `nvidia-smi` also provides `libnvidia-ml.so.1`. The NVML *link* stub (`libnvidia-ml.so` under the toolkit `stubs/` directory) is what CMake's `CUDA::nvml` target uses at build time. At run time the dynamic loader opens `libnvidia-ml.so.1`.

`nvcc` is often installed at `/usr/local/cuda/bin/nvcc` and is not on `PATH`. The CMake file uses that path when `CMAKE_CUDA_COMPILER` is unset.

## Build

From this directory:

```bash
mkdir build
cd build
cmake ..
make -j$(nproc)
```

CMake selects the GPU architectures visible on this machine (`CMAKE_CUDA_ARCHITECTURES=native`). Override it if you need a specific architecture, for example `cmake -DCMAKE_CUDA_ARCHITECTURES=89 ..`.

## Run

```bash
./gpu_monitor
```

`gpu_monitor` allocates 2 GiB with `cudaMalloc`, prints memory before and after, fills the buffer with a CUDA kernel, waits for Enter, calls `cudaFree`, and prints memory again. Memory figures are used/total. CUDA used is total minus free from `cudaMemGetInfo`. NVML used and total come from `nvmlDeviceGetMemoryInfo`.

```text
2026-12-04 21:28:01   before   GPU 0%   MEM 0%   CUDA 7.82/15.57 GiB   NVML 8.24/15.99 GiB
2026-12-04 21:28:01   malloc   GPU 0%   MEM 0%   CUDA 9.82/15.57 GiB   NVML 10.24/15.99 GiB
```

Ctrl+C (and SIGTERM) release the allocation and shut NVML down.

The CUDA device is ordinal 0, so `CUDA_VISIBLE_DEVICES` selects the GPU. NVML is then opened on that same GPU by PCI bus id. The CUDA ordinal and the NVML index are both printed because they are not the same numbering space.

## What an SM is

A streaming multiprocessor is the GPU's unit of execution. The chip contains a fixed number of them. `cudaGetDeviceProperties` reports that count as `multiProcessorCount`. This program prints it as **Streaming Multiprocessors**.

An SM holds registers, shared memory, L1 cache, load/store units, and the CUDA cores that run instructions. The SM count is a hardware property. It does not rise and fall while a kernel runs. A kernel uses some of those SMs; this program cannot see which ones.

## What a CUDA core is

A CUDA core is a scalar arithmetic lane inside an SM (for example an FP32 ALU). Marketing "CUDA core" counts are cores per SM multiplied by the SM count. The CUDA Runtime does not return that product, and this program does not look it up from a table. A table would be an inference, not a measurement.

A CUDA core count would also be a capacity number, like the SM count. It would still not tell you how many cores are issuing an instruction at one instant. That is a profiler question.

## What a warp is

The SM schedules threads in groups of 32. That group is a warp. `warpSize` from `cudaGetDeviceProperties` is 32 on current NVIDIA GPUs. Threads in a warp share a program counter schedule: when they take different branches, the warp runs the branches one after another.

Utilization percentages from NVML do not say how many warps are resident or how often they stall. Warp occupancy and stall reasons come from CUPTI metrics or Nsight.

## What a CUDA thread block is

A thread block is the group of threads you launch together with the `<<<blocks, threads>>>` configuration. Threads in one block can share shared memory and can synchronize with `__syncthreads`. They are scheduled onto one SM as a whole block (a block does not split across SMs).

This program launches the fill kernel with 256 threads per block. 256 is a software choice. The hardware limit is `maxThreadsPerBlock`, which is printed with the device properties and is usually 1024.

Several blocks may sit on one SM at the same time when registers and shared memory allow it. This kernel uses no shared memory and only a handful of registers, but this program does not query occupancy. Occupancy would be a calculated limit or a CUPTI measurement, and those are different things.

## What `cudaMalloc` allocates

`cudaMalloc` reserves **device global memory** for the current CUDA context and returns a device pointer. The pointer is not a host address. The memory stays reserved until `cudaFree`, or until the process exits and the driver tears the context down.

The size passed here is `gibibytes * 1024^3` bytes. The fill kernel treats that buffer as an array of `float` (4 bytes per element).

`cudaMemGetInfo` then reports less free memory, because free memory is what this context can still allocate. The "used" figure in the CUDA section is **calculated** in this process as total − free. CUDA does not hand back a used-byte counter.

## Why allocation is not computation

`cudaMalloc` reserves memory. It does not run the fill kernel, and it does not mean the SMs are executing your code. After a successful `cudaMalloc` the monitor can show a higher used-memory number and a GPU utilization of 0%.

Computation starts when a kernel is launched (`fillFloatKernel<<<blocks, threads>>>` in this program). `cudaDeviceSynchronize` returns after that kernel has finished. A utilization sample taken after the synchronize can again read 0%. The evidence that the kernel ran is the synchronize call plus the readback of the first and last floats, not the utilization percentage that happens to be visible a moment later.

NVML's GPU utilization is the fraction of a driver sample window during which at least one kernel was executing. A short kernel can finish between samples and leave no trace in the next percentage.

## How CUDA schedules blocks onto SMs

The launch configuration describes a grid:

- threads per block: 256 in this experiment
- thread blocks: enough blocks to cover every float, rounded up
- logical threads: `blocks * threads per block`

The hardware then places whole blocks onto SMs that have room for them. Each block is split into warps of `warpSize` threads. The SM's warp schedulers pick resident warps and issue their instructions. Blocks wait until an SM can take them. When a block finishes, another waiting block can take its place.

Logical threads launched are the size of that grid. The GPU executes a subset of those warps at the same time. The subset depends on registers, shared memory, the number of SMs, and the warp schedulers. None of those live choices are returned by `cudaGetDeviceProperties`, `cudaMemGetInfo`, or `nvmlDeviceGetUtilizationRates`.

If the element count is a multiple of 256, the logical thread count equals the element count. That equality only means the grid has one thread per element. It still does not mean those threads were resident together.

## Why NVML and CUDA memory readings differ

The two sections are different instruments pointed at the same GPU.

`cudaMemGetInfo` answers: how much memory can **this CUDA context** still allocate, and what does the runtime call the total. Used is then calculated as total − free. That total is the memory the CUDA driver exposes to the context. It is often a little smaller than the physical framebuffer because the driver keeps a reserve.

`nvmlDeviceGetMemoryInfo` answers: from the management library, how much framebuffer is total, used, and free on the **device**. Used includes allocations from every process, plus context and driver overhead the NVML accounting attributes to the GPU. This program calls the v1 API, as specified. The v2 API (`nvmlDeviceGetMemoryInfo_v2`) accounts reserved memory separately and is not used here.

The readings also diverge for ordinary reasons:

- Other processes can hold memory that NVML counts and that `cudaMemGetInfo` only reflects as a smaller free value.
- The two calls are sequential, so a concurrent allocation can land between them.
- The CUDA "used" number is a subtraction. The NVML "used" number is a field the driver filled in. They are not required to match, and this program does not adjust one to fit the other.

Compare the two sections as two measurements. Do not treat a difference between them as a bug in the monitor.

## What we can observe now, and what needs CUPTI or Nsight

Visible in this milestone, and labeled as such:

| Kind | What | Where it comes from |
| --- | --- | --- |
| Hardware property | Name, compute capability, SM count, warp size, max threads per SM, max threads per block, global memory size | `cudaGetDeviceProperties` |
| Hardware property | Peak memory clock and peak core clock, when the runtime still fills those deprecated fields | `cudaGetDeviceProperties` |
| Hardware property | Maximum SM clock and maximum memory clock | `nvmlDeviceGetMaxClockInfo` |
| Device sample | Free and total bytes this context can see; used bytes calculated from them | `cudaMemGetInfo` |
| Device sample | Total, used, and free framebuffer bytes | `nvmlDeviceGetMemoryInfo` |
| Device sample | GPU utilization and memory utilization percentages | `nvmlDeviceGetUtilizationRates` |
| Software fact | Elements, threads per block, blocks, logical threads | the launch configuration this process chose |
| Completion check | First and last float after the fill | `cudaMemcpy` after `cudaDeviceSynchronize` |

Not visible here, and not estimated:

- Which SMs ran a kernel, and for how long
- Resident warps, eligible warps, and warp-scheduler stalls
- Achieved occupancy
- Per-kernel start and stop timestamps (CUPTI activity tracing)
- A trace of every CUDA allocation made by a framework (CUPTI or driver-API hooks)
- Nsight metrics such as SM throughput or DRAM bandwidth
- How many CUDA cores are executing at one instant

GPU utilization is a single device-level percentage. It means "a kernel was running during some of the driver's sample window." It does not name an SM.

`clockRate` and `memoryClockRate` in `cudaDeviceProp` are deprecated. On recent toolkits they often come back as 0. The monitor prints that as "not reported" and still prints the NVML maximum clocks.

Those two core-clock queries are different measurements. `clockRate` is the frequency stored in the CUDA device property. `nvmlDeviceGetMaxClockInfo` with `NVML_CLOCK_SM` is the maximum SM clock. They can disagree. Both lines stay in the output with their source. `memoryClockRate` is documented as a peak memory clock and is printed separately from the NVML maximum memory clock.

## Layout

```text
gpu-monitor/
├── CMakeLists.txt
├── README.md
├── include/
│   ├── cuda_monitor.hpp     CUDA device properties, memory, allocation, launch
│   ├── nvml_monitor.hpp     single-device NVML (allocation experiment)
│   ├── nvml_inventory.hpp   every NVML device + compute processes
│   ├── gpu_api_error.hpp
│   └── gpuobs_probe.hpp     optional gpuobs_name_region hook
├── src/
│   ├── main.cpp             allocation experiment (gpu_monitor)
│   ├── inject.cpp           libgpuobs_inject.so (CUPTI)
│   ├── collect.cpp          gpuobs_collect
│   ├── nvml_inventory.cpp
│   ├── cuda_monitor.cpp
│   └── nvml_monitor.cpp
├── cuda/
│   └── gpu_kernels.cu       fillFloatKernel
├── api/
│   ├── server.py            FastAPI: snapshot, models, load/stop
│   ├── config.py            ready models from model-server/models.yaml
│   ├── launcher.py          docker compose one slot onto one GPU
│   └── static/index.html    GPU list + card detail
└── model-server/            VoicEra model slots (moved here for the lab)
```

Busy CUDA cores, resident warps, and which SM holds which bytes stay blank. Those are not in CUPTI activity records, and this repo does not invent them.

## Failure behavior

Every CUDA and NVML call checks its return value. On failure the program prints the API name and the driver's error string, frees a live `cudaMalloc` through the `CudaBuffer` destructor, shuts NVML down, and exits with status 1. A bad command line exits with status 2. Ctrl+C during the monitor, or during the allocation hold, releases resources and exits with status 130.
