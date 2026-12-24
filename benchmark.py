"""Reproducible RayLab V5 benchmark; timings exclude JIT warm-up and reference.
Run separately from the interactive renderer for consistent measurements.
"""
import argparse, csv, math, os, platform, time
from pathlib import Path
import numpy as np
from numba import get_num_threads, set_num_threads
from skimage.metrics import structural_similarity
from raylab_cpu_fixed import (Camera, F, initial_shapes, scene_arrays,
    sampling_buffers, adaptive_pass, display_adaptive, guide_pass)
from neural_denoiser import NeuralDenoiser


def render(args, spp, adaptive, min_spp, relative, absolute, seed):
    w,h=args[:2]
    b=sampling_buffers(w,h)
    primary=paths=shadows=0
    start=time.perf_counter()
    for p in range(spp):
        n,r,s,remaining=adaptive_pass(*b,adaptive,min(spp,min_spp),
            F(relative),F(absolute),seed,p,*args)
        primary+=n;paths+=r;shadows+=s
        if adaptive and not remaining:break
    image=display_adaptive(b[0],b[1])
    ms=(time.perf_counter()-start)*1000
    return image,b[1],primary,paths,shadows,remaining,ms


def metrics(image,ref):
    mse=float(np.mean((image-ref)**2,dtype=np.float64))
    return mse,(-10*math.log10(mse) if mse else math.inf),float(structural_similarity(
        ref,image,channel_axis=2,data_range=1.0))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',default='raylab_benchmark.csv')
    p.add_argument('--width',type=int,default=192)
    p.add_argument('--height',type=int,default=128)
    p.add_argument('--spp',type=int,default=32)
    p.add_argument('--reference-spp',type=int,default=256)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--seed',type=int,default=4050)
    p.add_argument('--threads',type=int,default=min(8,get_num_threads()))
    p.add_argument('--bounces',type=int,default=4)
    p.add_argument('--min-spp',type=int,default=8)
    p.add_argument('--relative',type=float,default=.08)
    p.add_argument('--absolute',type=float,default=.015)
    p.add_argument('--scenes',nargs='+',choices=['open','cornell'],default=['open','cornell'])
    p.add_argument('--cpu-denoiser',action='store_true')
    a=p.parse_args()
    if min(a.width,a.height)<7 or min(a.spp,a.repeats,a.bounces,a.min_spp,a.threads)<1 or a.reference_spp<=a.spp or min(a.relative,a.absolute)<0 or not (0<=a.seed<2**32):
        p.error('dimensions >=7, positive counts, reference spp > spp, nonnegative tolerances, uint32 seed required')
    set_num_threads(a.threads)
    model=NeuralDenoiser(prefer_gpu=not a.cpu_denoiser)
    rows=[]
    for scene in a.scenes:
        cam=Camera();cam.reset(scene=='cornell')
        args=(a.width,a.height,cam.position,*cam.basis(),cam.fov,
              *scene_arrays(initial_shapes(),scene=='cornell'),a.bounces)
        print(f'{scene}: warm-up and reference ({a.reference_spp} spp)',flush=True)
        # Same dimensions and types as measured workloads; initialize CNN/guide.
        warm=render(args,2,True,a.min_spp,a.relative,a.absolute,a.seed)
        t=time.perf_counter();guide=guide_pass(*args);guide_ms=(time.perf_counter()-t)*1000
        model.infer(warm[0],guide,warm[1])
        # Measure warmed guide generation, not JIT compile.
        t=time.perf_counter();guide=guide_pass(*args);guide_ms=(time.perf_counter()-t)*1000
        ref_seed=(a.seed+0xA511E9B3)&0xffffffff
        ref=render(args,a.reference_spp,False,a.min_spp,a.relative,a.absolute,ref_seed)[0]
        for repeat in range(1,a.repeats+1):
            seed=(a.seed+repeat-1)&0xffffffff
            for adaptive in (False,True):
                image,counts,primary,paths,shadows,remaining,render_ms=render(
                    args,a.spp,adaptive,a.min_spp,a.relative,a.absolute,seed)
                for cnn in (False,True):
                    inference_ms=0.;out=image
                    if cnn:
                        t=time.perf_counter()
                        out=model.infer(image,guide,counts if adaptive else a.spp)
                        inference_ms=(time.perf_counter()-t)*1000
                    mse,psnr,ssim=metrics(out,ref)
                    row=dict(version='5',scene=scene,repeat=repeat,seed=seed,
                        reference_seed=ref_seed,width=a.width,height=a.height,bounces=a.bounces,
                        max_spp=a.spp,reference_spp=a.reference_spp,min_spp=min(a.min_spp,a.spp),
                        relative_tolerance=a.relative,absolute_tolerance=a.absolute,
                        sampler='adaptive' if adaptive else 'uniform',denoiser=model.backend if cnn else 'Off',
                        render_ms=render_ms,guide_ms=guide_ms if cnn else 0,
                        inference_ms=inference_ms,total_sequential_ms=render_ms+(guide_ms+inference_ms if cnn else 0),
                        avg_spp=float(counts.mean()),min_actual_spp=int(counts.min()),max_actual_spp=int(counts.max()),
                        primary_samples=primary,path_rays=paths,shadow_rays=shadows,
                        intersection_rays=paths+shadows,rays_per_second=(paths+shadows)*1000/max(render_ms,.001),
                        sample_savings_percent=100*(1-primary/(a.width*a.height*a.spp)),
                        convergence_percent=100*(1-remaining/(a.width*a.height)) if adaptive else 0.,
                        mse=mse,psnr_db=psnr,ssim=ssim,threads=get_num_threads(),
                        platform=platform.platform(),cpu=platform.processor() or platform.machine(),
                        numpy=np.__version__,onnxruntime=getattr(model.ort,'__version__','unavailable'))
                    rows.append(row)
                    print(f'{scene} #{repeat} {row["sampler"]} / {row["denoiser"]}: {row["avg_spp"]:.2f} spp, {row["total_sequential_ms"]:.1f} ms, PSNR {psnr:.2f}, SSIM {ssim:.4f}',flush=True)
    dest=Path(a.output).expanduser().resolve()
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(dest.suffix+'.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    os.replace(tmp,dest)
    print(f'Saved {len(rows)} rows to {dest}',flush=True)

if __name__=='__main__':
    main()
