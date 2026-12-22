# RayLab CPU V4.0 — CUDA CNN denoiser

The existing high-speed FP32 BVH CPU path tracer keeps rendering rays. A
separate, geometry-aware CNN denoises display snapshots asynchronously:
**CPU ray trace -> cached geometry guides -> NVIDIA CUDA FP16 CNN -> CPU RGB8 display**.

## Install and run on Windows / RTX 4050

1. Extract the entire ZIP into one folder. Keep both Python files and both
   ONNX model files together. Python 3.12 (64-bit) is recommended.
2. Update your NVIDIA display driver to a CUDA-12-compatible release.
3. Open Command Prompt in that extracted folder and create an isolated venv:

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
.venv\Scripts\python.exe neural_denoiser.py
.venv\Scripts\python.exe raylab_cpu_fixed.py
```

The diagnostic script reports the **actual** selected provider and warmed
inference/host-transfer time. When the GPU backend initializes successfully,
expect `CNN · ONNX CUDA FP16` (or FP32 if necessary). If it reports ONNX CPU,
inspect the printed fallback reason. ONNX Runtime's CUDA EP requires a
compatible NVIDIA driver, CUDA runtime and cuDNN. The GPU requirements pin the
CUDA 12 generation of ONNX Runtime and include its NVIDIA runtime extras.
Do not install both `onnxruntime` and `onnxruntime-gpu` in the same venv.

CUDA EP setup and DLL troubleshooting:
https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider

To use CPU-only ONNX in a separate virtual environment, install
`requirements-cpu.txt` instead. If ONNX Runtime or the model files are absent,
the original geometry-aware CPU neural filter remains available.

## Use

Enable **Neural denoising** in Scene and display. The adjacent label reports
the actual backend. Hover the label for CUDA/CPU fallback diagnostics.
Denoising on/off does not discard ray samples. The first raw frame appears
while the CNN starts, then the latest denoised result replaces it. The first
run may take longer while Numba and ONNX Runtime initialize.

GPU inference runs on an independent worker with one in-flight job and one
replaceable pending job. The CPU ray worker keeps accumulating samples,
never waiting on a GPU inference. CPU ONNX inference uses one thread. The
preexisting Numba fallback limits itself to two threads in its worker.
Frame/scene revisions and denoising epochs reject obsolete results. The CNN
runs on display snapshots (first, second, every fourth, and final pass);
it does not modify the unbiased FP32 ray accumulation buffer.

The CUDA device defaults to device 0. For multiple NVIDIA GPUs, set
`RAYLAB_CUDA_DEVICE` before launching.

## Models

- `neural_denoiser.py`: ONNX Runtime backend, FP16/FP32 selection, CPU fallback,
  cached feature packing, and asynchronous inference queue.
- `raylab_cnn_fp16.onnx`: GPU-preferred 16-bit model.
- `raylab_cnn_fp32.onnx`: CUDA FP32 and ONNX CPU model.
- `raylab_cpu_fixed.py`: existing interactive BVH renderer, now imports the backend.

The four-layer residual CNN has **6,531 learned parameters** and 10 input
channels: tone-mapped RGB, normal XYZ, normalized log depth, roughness,
object-edge mask and log sample count. Its dilated convolutions provide a
17x17 receptive field; the residual directly corrects noisy RGB.
It was trained on 20 varied RayLab scenes, with 1–32 spp inputs and
independent 192-spp reference images, then evaluated on four held-out
RayLab scenes. Weights are included; no training or PyTorch install needed.

Held-out display-space mean squared error, averaged across all 24 held-out
image/sample-count pairs:
- raw noisy: 0.00713724
- ONNX CNN: 0.00137396
- reduction: 80.75%

The FP16 and FP32 graphs were checked and compared using ONNX Runtime CPU;
on the tested input their maximum absolute output difference was 0.000552.
The actual CUDA provider could not be tested in the CPU-only development
environment. No RTX 4050 latency or speedup is claimed. Your actual
performance depends on driver, resolution, GPU power state and hardware.
Denoising can still soften small details, reflective highlights or
geometry outside the training scenes; toggle it off to inspect raw output.

## Tests

```bat
.venv\Scripts\python.exe raylab_cpu_fixed.py --self-test
.venv\Scripts\python.exe neural_denoiser.py
```

Existing OLED interface, WASD/Shift controls, Cornell box, object editor,
emission, BVH and progressive FP32 rendering are retained.
