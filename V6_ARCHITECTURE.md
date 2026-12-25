# RayLab V6 code map and research explanation

V6 preserves V5.1's actual CPU FP32 path tracer and firefly fix. The source is
organized into labeled sections and the new neural sampling and theme code
are separate modules, rather than adding more large blocks to the renderer.

## Runtime modules

| Module | Responsibility |
|---|---|
| raylab_cpu_fixed.py | Scene/camera, scalar BVH kernels, direct/indirect lighting, sample accumulation, worker and Qt application |
| neural_sampler.py | Compact learned error CNN, feature packing, checkpoint scheduling, neural/variance continuation mask, error heatmap |
| neural_denoiser.py | Original pretrained residual CNN, CUDA FP16 preferred, persistent GPU I/O buffers, independent latest-frame inference worker |
| performance_monitor.py | DRS, presets, sample heatmap, GPU/CPU telemetry and FPS |
| ui_theme.py | Original OLED-black / green theme, app icon, reusable setting icons and hover help |
| benchmark.py | Reproducible 6-condition ablation (uniform, variance, neural, each raw/CNN) |
| train_uncertainty.py | Reproducible data generation, NumPy training and ONNX export for the new predictor (not needed for normal rendering) |
| test_v5.py, test_fireflies.py, test_v6.py | Geometry, rendering, sampling, lighting, UI and learned-feedback regressions |

## What is genuinely neural about sampling?

The separate model `raylab_uncertainty_fp32.onnx` is a trained **two-layer
CNN**, with 1,213 trainable parameters. A 3x3 convolution consumes 11 channels
and produces 12 hidden channels; ReLU is followed by a 1x1 convolution. A
bounded inverse-log transform yields expected per-pixel mean absolute RGB
error in normalized display space. Features are RGB (3), first-hit normals
(3), log depth, roughness, edge mask, log SPP and log luminance standard error.
The output is an empirical error predictor, not a calibrated probability or
Bayesian uncertainty estimate. Its task is independent of display denoising.

The included training procedure randomizes scene, material, camera and
emissive-object settings. It learns from uniform and variance-adaptive
4/8/16/32-SPP snapshots, against independent 128-SPP reference renders.
12 training scenes and 4 different held-out scenes were used. See
`uncertainty_training.json` for measured generalization and ONNX export error.
No network inference or extra training library is required at runtime.

## Feedback loop

1. Existing Numba kernel accumulates FP32 radiance, per-pixel counts, mean
   luminance and Welford M2. Variance-only stopping uses the original
   absolute + relative tolerance rule.
2. At minimum SPP, approximately every four passes thereafter, and on early
   convergence, the renderer evaluates the error CNN. It caches geometry
   encoding and runs no feedback during camera motion.
3. Set `active = (variance_not_converged OR predicted_error > neural_limit)`
   subject to the configured maximum SPP. This can reactivate previously
   stopped pixels. The Numba traversal checks a boolean guard before
   allowing a pixel to stop between checkpoints.
4. The GPU/CPU denoiser remains an independent display-only asynchronous task.
   Disabling display denoising does not disable neural sampling.
5. When the current render reaches its requested maximum passes or all
   active pixels converge, sampling stops. Old camera versions are discarded.

A stricter neural limit allocates additional rays when the model predicts
residual error, potentially improving image quality but increasing workload.
This conservative union cannot be advertised as universally faster than
variance-only. Both adaptive modes can save rays relative to uniform.
The learned criterion operates on display error while variance is linear
luminance; the threshold is a heuristic, not a formal error guarantee.
Prediction uses a small synchronous checkpoint inside the background render
thread so sample allocation is deterministic; display CNN processing remains
asynchronous. Checkpoint latency and initialization can add overhead.
CUDA is preferred for the small FP32 sampling CNN; ONNX CPU is the fallback,
and variance-only is retained if the model or runtime is unavailable.
The actual provider is displayed. RTX 4050 performance requires measurement.

## Controls

- Scene tab: Cornell, display CNN, telemetry, sample count/learned-error
  heatmaps and objects. Object tab: selected material and its controls.
- Render tab: resolution, presets, max/min SPP, bounces, variance and neural
  sampling controls, neural limit, error tolerances and dynamic preview.
- Tests tab: seeded benchmark CSV.
- F1 overlay, F3 density, F4 display CNN, F5 benchmark, F7 learned-error map.
- Hover the visible circled **i** beside each setting for a description.
- Original RayLab icon is bundled as a multiresolution Windows ICO and PNG.
  Native Windows caption remains dark using the existing DWM attributes.

The material shader, BVH, FP32 operations and bounded emitter estimator are
retained. Neural model and GUI code are explicitly separated; no proprietary
NVIDIA logo, artwork or interface assets are used.
