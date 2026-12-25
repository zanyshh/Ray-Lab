# V6 validation summary

Measured on CPU (Linux), 4 Numba threads, 96×64, 16 maximum SPP, 128 reference SPP, 4 bounces, 2 repeats. ONNX CPU FP32 used for both models. Neural threshold 0.020. The table compares raw output before display denoising; the CSV contains all 36 raw/CNN rows.

|Scene|Sampler|Mean SPP|Mean PSNR (dB)|Mean sequential time (ms)|Primary samples saved|
|---|---|---:|---:|---:|---:|
|open|uniform|16.00|39.85|22.95|0.0%|
|open|adaptive|9.47|39.61|16.68|40.8%|
|open|neural|9.52|39.78|17.46|40.5%|
|cornell|uniform|16.00|29.75|58.29|0.0%|
|cornell|adaptive|12.67|28.98|54.73|20.8%|
|cornell|neural|13.32|29.70|61.40|16.8%|
|emissive|uniform|16.00|40.13|30.15|0.0%|
|emissive|adaptive|9.61|39.71|26.85|39.9%|
|emissive|neural|9.63|39.57|25.07|39.8%|

Neural prediction improved raw Cornell and open PSNR over variance-only in this small test; emissive raw PSNR decreased. This is not a universal quality/speed guarantee. Raw and CNN outputs share a sampled input within each mode, while changing the active mask changes subsequent row-stream draws across modes. The timings are warmed sequential workload timings, not viewport FPS. The new sampling CNN can add ray work and inference overhead; the model should be validated on more independent scenes.

## Tests
- Original geometry/material and Cornell self-test: PASS
- V5.1 bounded direct-light/occlusion regression: PASS
- V5 deterministic sampler, denoising, DRS, heatmap, UI: PASS
- V6 deterministic neural ray allocation, CPU fallback, map, independent display/sampling toggles, icon/help controls: PASS
- ONNX training export verified against NumPy on a non-training tensor: max absolute output difference 2.32e-8
- CUDA provider, NVML, native Windows titlebar: require target-hardware validation

Focused Cornell regression (64×48, max 16 spp, neural limit .012): uniform 49,152 samples; variance 35,502; neural 40,368. The guard actually alters the workload, staying below the uniform budget.
