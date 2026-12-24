# RayLab V5 — intelligent software ray tracing

V5 upgrades the original Numba FP32 CPU path tracer and stackless BVH without replacing the OLED UI, navigation, editable shapes, materials, emission, Cornell box or V4's trained ONNX models.

## Windows / RTX 4050
Extract the **entire ZIP**. In Command Prompt inside the RayLab_V5 folder:

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
.venv\Scripts\python.exe neural_denoiser.py
.venv\Scripts\python.exe raylab_cpu_fixed.py
```

Python 3.12 (64-bit) is recommended for compatibility with binary packages; newer versions may work if all dependency wheels are available. Update the NVIDIA driver for the CUDA 12 generation of ONNX Runtime. The GPU requirements include its CUDA/cuDNN runtime extras. Do not install both CPU and GPU ONNX Runtime wheels in the same venv. If CUDA cannot initialize, RayLab tries GPU FP32 then CPU FP32, and if ONNX is unavailable uses the preexisting CPU fallback filter. The diagnostic prints the actual backend and warmed inference time. GPU selection: set RAYLAB_CUDA_DEVICE (default 0). For CPU-only systems install requirements-cpu.txt instead. Linux/macOS venv commands use `.venv/bin/python` (CUDA requires compatible NVIDIA support). No PyTorch, ONNX exporter, OpenCV or internet inference needed.

## Controls
- WASD: move; Shift: sprint; Space/Ctrl: rise/descend; RMB: mouse look; Esc: release.
- Cornell box: change environment without deleting objects. Add cubes and spheres; edit color, roughness (0 mirror, 1 matte), position, size, rotation and emission.
- **F1:** performance overlay. FPS counts actual distinct displayed image updates in a rolling window, not Qt paint calls or completed full-quality frames. Idle FPS is zero. Frame-time history measures accepted display update intervals; CPU pass and CNN inference have separate timings.
- **F3:** sample density heatmap. Blue = zero, red = maximum requested SPP, with cyan/green/yellow intermediate values. Same scale throughout each render. Clicking the toggle off restores the most recent rendered RGB.
- **F4:** CNN on/off without clearing accumulation.
- **F5:** quick fixed-scene benchmark CSV (two scenes, 192x128, 32 versus 128 reference spp, one repeat). Rendering is paused for the separate benchmark process.
- CPU monitoring is system-wide utilization and RayLab resident RAM; GPU utilization and VRAM are device-wide via optional NVIDIA NVML. Unavailable readings show a dash. CUDA latency includes host transfer/packing; actual hardware may differ.

## Rendering presets
| Preset | Width cap | Max SPP | Bounces | Moving preview target |
|---|---:|---:|---:|---:|
| Ultra Performance | 240 | 8 | 2 | 60 FPS |
| Performance | 240 | 16 | 3 | 60 FPS |
| Balanced | 384 | 32 | 4 | 30 FPS |
| Quality | 640 | 64 | 6 | 30 FPS |
| Ultra Quality | 960 | 128 | 8 | DRS off |

Presets enable adaptive sampling and CNN; settings remain editable. Dynamic resolution adjusts the one-sample, low-bounce moving preview based on exponentially smoothed compute latency, with hysteresis, from 96 pixels wide to the chosen cap. DRS is a best-effort target, not a guaranteed frame rate. It restores full preset resolution when movement stops. With DRS off, the original fixed 160-pixel moving preview remains.

## Adaptive sampling design
Each pixel maintains FP32 color sum, luminance mean and M2 (Welford online variance), integer sample count and active flag. After minimum SPP and every two samples, stop sampling that pixel when
`1.96 * sqrt(M2/(n-1)/n) <= absolute_error + relative_error * abs(mean)`.
Only remaining active pixels generate rays. Display uses the actual pixel-specific count rather than a global divisor. Primary samples, path intersection rays and shadow rays are reported separately. The confidence rule is a heuristic, not a statistical guarantee: rare bright paths can be missed and stopping may bias results. Increase minimum SPP or lower tolerances to improve detail, or switch adaptive sampling off for a uniform reference. Performance depends on scene, variance, hardware and overhead.

## Neural denoising
V4's four-layer residual CNN (6,531 learned parameters, 17x17 receptive field) and trained FP16/FP32 ONNX graphs are preserved. Channels: RGB, normals, depth, roughness, object-edge mask and log samples. V5 passes the spatial count map as the sample channel and tapers denoising per pixel above 32 spp. The original CNN was trained on uniform SPP; the per-pixel variant is experimental, not retrained.
An independent host inference worker uses one in-flight and one replaceable pending snapshot; stale revisions/epochs are rejected. Persistent CUDA I/O buffers are reused at fixed dimensions, with a host-to-GPU input transfer and GPU-to-host output transfer; if binding is unsupported the normal CUDA path is tried. Geometry channels are cached; CPU render work overlaps inference and accumulation is not overwritten. ONNX CPU uses one thread. CUDA execution can still involve provider-assigned CPU operations. No CUDA performance is claimed without measuring your machine.

## Reproducible benchmark
```bat
.venv\Scripts\python.exe benchmark.py --output results.csv --width 192 --height 128 --spp 32 --reference-spp 256 --repeats 3 --seed 4050 --threads 4
```
Use `--cpu-denoiser` for a CPU-only comparison. Each scene compares uniform/adaptive sampling, both raw and CNN, with an independent higher-SPP uniform reference. Raw and CNN rows share identical sampled images. Seeded row/pass random streams make sampling deterministic on the tested platform; timing is not deterministic, and exact bits can differ across platforms/compiler versions. JIT and CNN warm-up excluded; render time includes tone mapping, total sequential time adds warmed geometry-guide construction and inference. It is not asynchronous viewport FPS. CSV includes scene, seed, reference seed, dimensions, bounces, tolerances, SPP, ray counts, timings, sample savings, display-space MSE/PSNR/SSIM and actual backend. For publication, use higher reference SPP (e.g. 512 or 1024), multiple seeds, report mean/variance, and verify on the RTX 4050. Higher PSNR/SSIM is better. 
Included `benchmark_example.csv` is an actual 96x64, 16 vs 64 SPP test, four Numba threads, CPU ONNX FP32; one repeat. It is a smoke benchmark, not evidence of RTX performance.

## Validation
```bat
.venv\Scripts\python.exe raylab_cpu_fixed.py --self-test
.venv\Scripts\python.exe test_v5.py
.venv\Scripts\python.exe test_v5.py --ui
.venv\Scripts\python.exe neural_denoiser.py
```
The original kernel/geometry/material tests and V5 deterministic adaptive sampling, per-pixel CNN, heatmap, DRS, telemetry and offscreen UI regressions were run successfully in Linux CPU-only development environment. Windows titlebar appearance, NVIDIA telemetry and actual CUDA inference must be tested on target hardware. The supplied models are local files and do not need training to run.

## Files
- raylab_cpu_fixed.py: main UI and FP32 BVH path tracer
- neural_denoiser.py: CNN, cached GPU I/O and asynchronous queue
- performance_monitor.py: monitoring, DRS, presets and heatmap
- benchmark.py: reproducible CLI/GUI benchmark
- test_v5.py: regression tests
- raylab_cnn_fp16.onnx and raylab_cnn_fp32.onnx: original trained models
- requirements-gpu.txt / requirements-cpu.txt: dependency lists
- benchmark_example.csv: measured CPU results
