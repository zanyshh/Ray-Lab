# RayLab V6 — intelligent software ray tracing

V6 upgrades V5.1 with **learned neural-guided adaptive sampling**, a fresh
OLED-black and green design, original titlebar icon, tabbed settings and
hoverable information badges. The original Numba FP32 CPU BVH path tracer,
firefly fix, controls, material editor, Cornell box and pretrained display CNN
remain intact. See [V6_ARCHITECTURE.md](V6_ARCHITECTURE.md) for the labeled code
map, the trained predictor and its feedback algorithm.

## V6 quick start and research modes
- On the **Render** tab, enable variance sampling plus neural-guided sampling
  for learned feedback. Disable neural guidance to compare variance-only,
  or disable variance sampling for uniform sampling.
- The **Neural limit** is a predicted mean absolute RGB error threshold in
  display space. Default 0.020; lower means stricter sampling and more rays.
  It is not a calibrated confidence interval.
- F7 displays the learned error map after its first checkpoint (not during
  camera motion). F3 displays actual SPP. The two heatmaps are mutually
  exclusive. F4 independently toggles the display CNN.
- Model evaluation takes place at sparse checkpoints in the background
  rendering worker; it can reactivate pixels and prevent high-risk pixels
  from stopping. The display CNN remains asynchronous.
- For six-condition reproducible benchmarking use the normal benchmark
  command; `--variance-only` omits learned sampling, `--neural-threshold`
  sets its error limit, and `--cpu-sampler` forces the learned sampler to CPU.
  `--cpu-denoiser` forces both model roles to CPU.
- Original V5.1 example CSV is retained as `benchmark_v5_1_reference.csv`.
  V6 benchmark example uses actual measured CPU results, not RTX 4050 data.
- The CUDA path is designed to use the RTX 4050 but actual GPU and Windows
  caption performance must be verified on the target PC.


## Windows / RTX 4050
Extract the **entire ZIP**. In Command Prompt inside the RayLab_V6 folder:

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
.venv\Scripts\python.exe neural_denoiser.py
.venv\Scripts\python.exe neural_sampler.py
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

## V5.1: emissive-light firefly fix
The bright grain around emitting spheres/cubes originated in uniform whole-surface light sampling: the inverse-square geometry term could become enormous near contact. V5.1 samples the solid angle subtended by a sphere (or the enclosing sphere of a box). When close, it switches to cosine-weighted hemisphere sampling. BVH visibility checks preserve occlusion; the estimator has bounded weights rather than a near-zero distance denominator. For the built-in thin area panel only, safely distant shading points keep efficient rectangular area sampling with a conservative minimum-distance bound; close points use bounded directional sampling instead. The built-in area panel and one emissive object are sampled separately, reducing random on/off direct lighting. For many user emitters, one of the other lights is randomly selected with its selection probability compensated. This does not clamp radiance or blur the raw image, so dim details, reflections and light colors remain. More shadow rays may be traced when multiple emitters are active; residual Monte Carlo grain and difficult glossy paths can still need more SPP. The original CNN is retained (not retrained).

The included comparison image uses actual 128x96 CPU renders at 8 uniform SPP, with a sphere emitting at strength 15. Against an independent V5.1 256-SPP reference, the floor region near the bright sphere (floor and reference blue > 0.66) had 85 versus 2 pixels more than 0.10 too bright in any channel, and RMSE dropped from 0.1139 to 0.0208. These are scene-specific results, not a universal guarantee. Both comparison images are raw, with the CNN disabled.
For a new benchmark of this scene, add `--scenes emissive` to the CLI. The default quick benchmark remains open and Cornell.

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
Use `--cpu-denoiser` for a CPU-only comparison. Each scene compares uniform/variance-adaptive/neural-guided sampling, both raw and CNN, with an independent higher-SPP uniform reference. Raw and CNN rows share identical sampled images. Seeded row/pass random streams make sampling deterministic on the tested platform; timing is not deterministic, and exact bits can differ across platforms/compiler versions. JIT and CNN warm-up excluded; render time includes tone mapping, total sequential time adds warmed geometry-guide construction and inference. It is not asynchronous viewport FPS. CSV includes scene, seed, reference seed, dimensions, bounces, tolerances, SPP, ray counts, timings, sample savings, display-space MSE/PSNR/SSIM and actual backend. For publication, use higher reference SPP (e.g. 512 or 1024), multiple seeds, report mean/variance, and verify on the RTX 4050. Higher PSNR/SSIM is better. 
Included `benchmark_example.csv` is an actual V6 96x64, 16 vs 128 SPP test, four Numba threads, CPU ONNX FP32; two repeats, open/Cornell/emissive scenes. Neural checkpoint costs and backend are logged; this is a smoke benchmark, not evidence of RTX performance.

## Validation
```bat
.venv\Scripts\python.exe raylab_cpu_fixed.py --self-test
.venv\Scripts\python.exe test_v5.py
.venv\Scripts\python.exe test_v5.py --ui
.venv\Scripts\python.exe test_fireflies.py
.venv\Scripts\python.exe test_v6.py --ui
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
- test_fireflies.py: bounded direct-light and occlusion tests
- firefly_comparison.png: actual before/after raw 8-SPP images

## Optional retraining of the neural sampler
The inference model is bundled; normal runtime requirements are unchanged.
To reproduce training, install the optional ONNX exporter: 
```bat
python -m pip install onnx
python train_uncertainty.py
```
The training script uses NumPy, Numba and ONNX; it regenerates the model and
training diagnostics in the current directory. Back up the existing model
before retraining. It does not retrain the original display denoiser.

## V6 additional files
- `neural_sampler.py`, `raylab_uncertainty_fp32.onnx`: learned sampling feedback
- `train_uncertainty.py`, `uncertainty_training.json`: training source and model evaluation
- `ui_theme.py`, `assets/`: original app icon and OLED-green controls
- `test_v6.py`: deterministic feedback and UI tests
- `V6_ARCHITECTURE.md`: code map and research method
