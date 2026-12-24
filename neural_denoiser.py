"""RayLab geometry-aware CNN denoising backend.

An exported ONNX model runs on CUDA FP16 if the NVIDIA execution provider
can initialize, otherwise ONNX CPU FP32 or the previous Numba neural filter.
No PyTorch dependency at runtime. A single background worker owns the session
and coalesces requests, so the ray tracer never waits for GPU inference.
"""
from __future__ import annotations

import math
import os
import threading
import time
from pathlib import Path

import numpy as np
from numba import njit, prange, get_num_threads, set_num_threads

F = np.float32
ZERO, ONE, TWO, HALF = F(0), F(1), F(2), F(.5)

# ----------------- Previous neural filter: no-ONNX fallback ---------------
@njit(cache=True, parallel=True, nogil=True, fastmath=True)
def guided_axis(image,guide,step,samples,vertical):
    """Separable 5-tap geometry-aware approximation to the old 25-tap filter."""
    height,width=image.shape[:2]
    out=np.empty_like(image)
    sigma=F(.14)+F(.45)/math.sqrt(F(max(1,samples)))
    inv_sigma2=ONE/(TWO*sigma*sigma)
    depth_factor=ONE/(F(.005)*F(step)*F(step))
    max_depth=F(.09)*F(step)
    for y in prange(height):
        for x in range(width):
            idx=guide[y,x,0]
            r,g,b=image[y,x,0],image[y,x,1],image[y,x,2]
            nx,ny,nz=guide[y,x,1],guide[y,x,2],guide[y,x,3]
            depth0=guide[y,x,4]
            rr,gg,bb,total=F(6)*r,F(6)*g,F(6)*b,F(6)
            for k in (-2,-1,1,2):
                yy=np.int64(y)+np.int64(k*step) if vertical else np.int64(y)
                xx=np.int64(x) if vertical else np.int64(x)+np.int64(k*step)
                if yy<0 or yy>=height or xx<0 or xx>=width or guide[yy,xx,0]!=idx: continue
                d=abs(guide[yy,xx,4]-depth0)
                if d>max_depth: continue
                nw=ONE
                if idx>=ZERO:
                    dot=nx*guide[yy,xx,1]+ny*guide[yy,xx,2]+nz*guide[yy,xx,3]
                    if dot<F(.75): continue
                    nw=dot*dot;nw*=nw;nw*=nw
                cr,cg,cb=image[yy,xx,0],image[yy,xx,1],image[yy,xx,2]
                dr,dg,db=r-cr,g-cg,b-cb
                weight=(F(4) if abs(k)==1 else ONE)*nw*math.exp(-d*d*depth_factor-(dr*dr+dg*dg+db*db)*inv_sigma2)
                rr+=cr*weight;gg+=cg*weight;bb+=cb*weight;total+=weight
            inv=ONE/total
            out[y,x,0]=rr*inv;out[y,x,1]=gg*inv;out[y,x,2]=bb*inv
    return out


def guided_filter(image,guide,step,samples):
    return guided_axis(guided_axis(image,guide,step,samples,False),guide,step,samples,True)


# TRAINED_WEIGHTS_BEGIN
# Trained on 8 RayLab scenes (open/Cornell, varying geometry, glossy materials
# and emissive objects): inputs at 1, 2, 4, 8, 16, 32 spp; targets at 96 independent spp.
# Held-out 2 scene checks reduced display-space MSE at every tested sample count.
# ReLU hidden layer, softmax weights over raw + 3 guided filter scales.
NN_W1 = np.array([
    [-1.3081846, -0.52841926, -1.3402089, 0.15435675, 0.37655488, -0.81427056, 1.3407269, 0.78195971, 0.10940285, -1.0291752, -0.74872917, 1.4153346],
    [-1.0484655, 1.4001011, -0.74681705, -1.1601266, -0.69930929, -1.0451385, 1.25105, -0.21345504, -0.039751392, -0.35652122, -1.4537706, 1.2830024],
    [-0.59025466, 1.4149507, -0.55612338, 0.065069817, -0.61709428, -0.64818805, 1.264294, -0.65225029, 0.12542604, -0.28495109, -1.428494, 0.93571037],
    [0.03020322, -0.54007173, 0.4592233, 0.23650415, 0.30534026, 0.32534072, 0.33341441, 1.5642972, -0.44298083, 0.41282609, 0.64884132, 0.093036942],
    [0.42800128, -0.50901765, 0.97044438, 0.69049376, 0.50239497, 0.8412329, -1.0577283, 1.1872303, -0.39179593, 0.69866937, 1.9067181, -0.52639979],
    [0.15937026, -0.31839684, 0.26369238, 0.10524277, -0.028044799, 0.086570539, 0.23265189, 0.43117255, -0.65065467, -0.10905654, -0.12941456, 0.52076286],
    [0.53191453, -0.44364482, -0.029950671, -0.093627438, 0.24762207, 0.38094223, 0.16576137, 1.0567964, -0.079836719, 0.10494372, -0.52497655, 0.13200156],
    [0.25089869, -0.42607659, 0.15623504, 0.099513672, 0.65073848, 0.38488576, 0.32851964, 1.5545022, 0.27116683, -0.17803885, 0.050369576, -0.13517207],
    [0.42849046, 0.069381066, 0.43917194, 0.55916226, 0.16489755, 0.39989984, -0.33251452, -0.40550628, 0.038401213, 0.18501541, 0.2077121, -0.11294058],
], dtype=np.float32)
NN_B1 = np.array([0.40566218, 0.58441842, 0.41561997, 0.16154245, 0.18593991, 0.32559615, 0.39705658, -0.12724374, -0.073047295, 0.39023423, 0.32661399, 0.12007592], dtype=np.float32)
NN_W2 = np.array([
    [-0.24109165, -0.2956073, -0.87215436, 0.8288148],
    [0.89441681, 1.5820718, -0.19702195, -0.91014874],
    [-0.26237032, -0.2110945, -0.60816514, 0.69836795],
    [-0.31751338, -0.075758025, 0.098938994, 0.51091278],
    [-0.58309001, -0.55647498, 0.18410388, 0.59185869],
    [-0.07623376, -0.45854777, -0.28225917, 0.90056235],
    [0.81010765, 0.87980837, 0.81099778, -1.5627629],
    [-3.2733018, -2.249907, 1.602906, 1.582929],
    [-0.030258672, 0.057758339, 0.23776275, -0.052672356],
    [-0.23054981, -0.00052077085, -0.72607946, 0.91193557],
    [-0.93929958, -3.0089276, 0.14682108, 1.8795995],
    [0.39589375, 0.70414484, 0.69269353, -1.1271441],
], dtype=np.float32)
NN_B2 = np.array([-0.12578642, 0.066934012, -0.14981189, 0.18955052], dtype=np.float32)
# TRAINED_WEIGHTS_END


@njit(cache=True, parallel=True, nogil=True, fastmath=True)
def neural_blend(image,a,b,c,guide,samples):
    height,width=image.shape[:2]
    out=np.empty_like(image)
    spp=F(math.log2(max(1,samples))/9)
    strength=min(ONE,math.sqrt(F(32)/F(max(1,samples))))
    for y in prange(height):
        for x in range(width):
            r0,g0,b0=image[y,x,0],image[y,x,1],image[y,x,2]
            r1,g1,b1=a[y,x,0],a[y,x,1],a[y,x,2]
            r2,g2,b2=b[y,x,0],b[y,x,1],b[y,x,2]
            r3,g3,b3=c[y,x,0],c[y,x,1],c[y,x,2]
            f0=spp
            f1=r0*F(.2126)+g0*F(.7152)+b0*F(.0722)
            f2=r1*F(.2126)+g1*F(.7152)+b1*F(.0722)
            f3=r2*F(.2126)+g2*F(.7152)+b2*F(.0722)
            f4=r3*F(.2126)+g3*F(.7152)+b3*F(.0722)
            f5=(abs(r1-r0)+abs(g1-g0)+abs(b1-b0))*F(1/3)
            f6=(abs(r2-r0)+abs(g2-g0)+abs(b2-b0))*F(1/3)
            f7=(abs(r3-r0)+abs(g3-g0)+abs(b3-b0))*F(1/3)
            f8=guide[y,x,5]
            z0,z1,z2,z3=NN_B2[0],NN_B2[1],NN_B2[2],NN_B2[3]
            for j in range(12):
                h=max(ZERO,NN_B1[j]+f0*NN_W1[0,j]+f1*NN_W1[1,j]+f2*NN_W1[2,j]+
                     f3*NN_W1[3,j]+f4*NN_W1[4,j]+f5*NN_W1[5,j]+f6*NN_W1[6,j]+
                     f7*NN_W1[7,j]+f8*NN_W1[8,j])
                z0+=h*NN_W2[j,0];z1+=h*NN_W2[j,1];z2+=h*NN_W2[j,2];z3+=h*NN_W2[j,3]
            m=max(z0,z1,z2,z3)
            w0,w1,w2,w3=math.exp(z0-m),math.exp(z1-m),math.exp(z2-m),math.exp(z3-m)
            inv=strength/(w0+w1+w2+w3)
            out[y,x,0]=r0*(ONE-strength)+(r0*w0+r1*w1+r2*w2+r3*w3)*inv
            out[y,x,1]=g0*(ONE-strength)+(g0*w0+g1*w1+g2*w2+g3*w3)*inv
            out[y,x,2]=b0*(ONE-strength)+(b0*w0+b1*w1+b2*w2+b3*w3)*inv
    return out


def cpu_fallback_denoise(image,guide,samples):
    # Separable filtering plus fused neural inference avoids the huge
    # HxWx4x3 candidate tensor and HxWx9/12 temporary feature tensors.
    a=guided_filter(image,guide,1,samples)
    b=guided_filter(a,guide,2,samples)
    c=guided_filter(b,guide,4,samples)
    return neural_blend(image,a,b,c,guide,samples)



# ------------------- RayLab's trained convolutional model -----------------
MODEL_DIR = Path(__file__).resolve().parent
MODEL_FP16 = MODEL_DIR / "raylab_cnn_fp16.onnx"
MODEL_FP32 = MODEL_DIR / "raylab_cnn_fp32.onnx"


def encode_guide(guide):
    """Six guide channels, matching training exactly, cached per camera/scene."""
    h,w = guide.shape[:2]
    out = np.empty((6,h,w), np.float32)
    out[:3] = np.moveaxis(guide[:,:,1:4], -1, 0)
    out[3] = np.clip(guide[:,:,4]*F(.25), ZERO, ONE)
    out[4] = guide[:,:,5]
    ids = guide[:,:,0]
    edge = np.zeros((h,w), np.float32)
    ex = ids[:,1:] != ids[:,:-1]
    ey = ids[1:,:] != ids[:-1,:]
    edge[:,1:] = np.maximum(edge[:,1:], ex)
    edge[:,:-1] = np.maximum(edge[:,:-1], ex)
    edge[1:,:] = np.maximum(edge[1:,:], ey)
    edge[:-1,:] = np.maximum(edge[:-1,:], ey)
    out[5] = edge
    return out


class NeuralDenoiser:
    """Lazy ONNX Runtime session. All session creation/inference is thread-owned."""
    def __init__(self, prefer_gpu=True):
        self.prefer_gpu = bool(prefer_gpu)
        self.session = None
        self.initialized = False
        self.backend = "Not initialized"
        self.detail = ""
        self.ort = None
        self.dtype = np.float32
        self._cuda_options = None
        self._last_guide = None
        self._guide_encoded = None
        self._packed = None
        self._packed_guide = None
        self._binding = None
        self._gpu_in = None
        self._gpu_out = None
        self._binding_key = None
        self._binding_failed = False

    def _session_options(self):
        o = self.ort.SessionOptions()
        o.graph_optimization_level = self.ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Keep the inference CPU footprint low so it cannot occupy all
        # rendering cores, including when CUDA is unavailable.
        o.intra_op_num_threads = 1
        o.inter_op_num_threads = 1
        o.execution_mode = self.ort.ExecutionMode.ORT_SEQUENTIAL
        o.add_session_config_entry("session.intra_op.allow_spinning", "0")
        o.add_session_config_entry("session.inter_op.allow_spinning", "0")
        o.log_severity_level = 3
        return o

    def _try_cpu(self, reason):
        self.session = None
        try:
            if self.ort is None:
                raise RuntimeError("ONNX Runtime is not installed")
            if not MODEL_FP32.is_file():
                raise FileNotFoundError(MODEL_FP32.name)
            self.session = self.ort.InferenceSession(
                str(MODEL_FP32), sess_options=self._session_options(),
                providers=["CPUExecutionProvider"])
            self.session.disable_fallback()
            self.dtype = np.float32
            self.backend = "CNN · ONNX CPU FP32"
            self.detail = reason
        except Exception as exc:
            self.session = None
            self.backend = "CPU neural fallback"
            self.detail = reason + "; ONNX CPU unavailable: " + str(exc)

    def _try_cuda(self, path, dtype, precision):
        if not path.is_file():
            raise FileNotFoundError(path.name)
        s = self.ort.InferenceSession(
            str(path), sess_options=self._session_options(),
            providers=[("CUDAExecutionProvider",self._cuda_options),"CPUExecutionProvider"])
        if "CUDAExecutionProvider" not in s.get_providers():
            raise RuntimeError("CUDA provider did not initialize")
        s.disable_fallback()
        self.session,self.dtype = s,dtype
        self._binding_key = None
        self._binding_failed = False
        self._binding = self._gpu_in = self._gpu_out = None
        self.backend=f"CNN · ONNX CUDA {precision}"
        self.detail="CUDAExecutionProvider initialized; CNN inference on NVIDIA GPU."

    def initialize(self):
        if self.initialized:
            return
        self.initialized = True
        try:
            import onnxruntime as ort
            self.ort = ort
        except (ImportError, OSError) as exc:
            self.backend = "CPU neural fallback"
            self.detail = "ONNX Runtime unavailable: " + str(exc)
            return
        providers = ort.get_available_providers()
        reason = "CUDA not available; available providers: " + ", ".join(providers)
        if self.prefer_gpu and "CUDAExecutionProvider" in providers:
            # Since ORT 1.21 this can load pip-installed NVIDIA runtime DLLs,
            # including on Windows. Driver installation is still separate.
            if hasattr(ort, "preload_dlls"):
                try:
                    ort.preload_dlls()
                except Exception:
                    pass  # Try the actual CUDA session before falling back.
            try:
                device=max(0,int(os.environ.get("RAYLAB_CUDA_DEVICE","0")))
            except ValueError:
                device=0
            self._cuda_options = {
                "device_id": str(device),
                "cudnn_conv_algo_search": "HEURISTIC",
                "do_copy_in_default_stream": "1",
            }
            failures = []
            for path, dtype, precision in ((MODEL_FP16,np.float16,"FP16"),
                                           (MODEL_FP32,np.float32,"FP32")):
                try:
                    # Never report failed CUDA initialization as GPU inference.
                    self._try_cuda(path,dtype,precision)
                    return
                except Exception as exc:
                    failures.append(f"{precision}: {exc}")
            reason = "CUDA session failed: " + "; ".join(failures)
        elif not self.prefer_gpu:
            reason = "CPU backend explicitly selected."
        self._try_cpu(reason)

    def _input(self, image, guide, samples):
        new_guide = guide is not self._last_guide
        if new_guide:
            self._last_guide = guide
            self._guide_encoded = encode_guide(guide)
        h,w = image.shape[:2]
        shape = (1,10,h,w)
        if (self._packed is None or self._packed.shape != shape
                or self._packed.dtype != np.dtype(self.dtype)):
            self._packed = np.empty(shape,dtype=self.dtype)
            new_guide=True
        self._packed[0,:3] = np.moveaxis(image,-1,0)
        if new_guide:
            self._packed[0,3:9] = self._guide_encoded
        if isinstance(samples,np.ndarray):
            self._packed[0,9]=np.log2(np.maximum(samples,1).astype(np.float32))/F(9)
        else:
            self._packed[0,9] = math.log2(max(1,int(samples)))/9
        return self._packed

    def _run_bound(self,packed):
        # Persistent device input/output OrtValues, one H2D and one D2H per
        # inference. If this ORT build cannot bind, use its standard run path.
        if not self.backend.startswith("CNN · ONNX CUDA") or self._binding_failed:
            return self.session.run(["denoised"],{"input":packed})[0]
        key=(tuple(packed.shape),packed.dtype.str)
        try:
            if self._binding_key!=key:
                device=int(self._cuda_options["device_id"])
                self._gpu_in=self.ort.OrtValue.ortvalue_from_shape_and_type(packed.shape,packed.dtype,"cuda",device)
                self._gpu_out=self.ort.OrtValue.ortvalue_from_shape_and_type((1,3,*packed.shape[2:]),packed.dtype,"cuda",device)
                self._binding=self.session.io_binding()
                self._binding.bind_ortvalue_input("input",self._gpu_in)
                self._binding.bind_ortvalue_output("denoised",self._gpu_out)
                self._binding_key=key
            self._gpu_in.update_inplace(packed)
            self._binding.synchronize_inputs()
            self.session.run_with_iobinding(self._binding)
            self._binding.synchronize_outputs()
            return self._gpu_out.numpy()
        except Exception as exc:
            self._binding_failed=True
            self._binding=self._gpu_in=self._gpu_out=None
            self._binding_key=None
            self.detail += " I/O binding unavailable; standard CUDA copy path."
            return self.session.run(["denoised"],{"input":packed})[0]

    def _cnn(self, image, guide, samples):
        result = self._run_bound(self._input(image,guide,samples))
        if self.backend.startswith("CNN · ONNX CUDA") and "CUDAExecutionProvider" not in self.session.get_providers():
            raise RuntimeError("CUDA execution provider disappeared")
        out = np.moveaxis(result[0],0,-1).astype(np.float32,copy=False)
        if not np.isfinite(out).all():
            raise ValueError("CNN returned non-finite output")
        if isinstance(samples,np.ndarray):
            strength=np.minimum(F(1),np.sqrt(F(32)/np.maximum(samples,1).astype(np.float32)))[...,None]
            return image+(out-image)*strength
        strength = min(1.0, math.sqrt(32.0/max(1,samples)))
        if strength < 1.0:
            out = image+(out-image)*F(strength)
        return out

    def infer(self, image, guide, samples):
        self.initialize()
        if self.session is not None:
            try:
                return self._cnn(image,guide,samples)
            except Exception as exc:
                if "CUDA" in self.backend:
                    # Some installations support FP32 CUDA but not FP16
                    # kernels. Retry once in FP32 before moving to CPU.
                    reason="CUDA inference failed: "+str(exc)
                    if self.dtype == np.float16:
                        try:
                            self.session=None
                            self._try_cuda(MODEL_FP32,np.float32,"FP32")
                            result=self._cnn(image,guide,samples)
                            self.detail += " FP16 unavailable; GPU FP32 selected."
                            return result
                        except Exception as gpu_exc:
                            reason += "; FP32 CUDA failed: "+str(gpu_exc)
                    self._try_cpu(reason)
                    if self.session is not None:
                        try:
                            return self._cnn(image,guide,samples)
                        except Exception as cpu_exc:
                            self.detail += "; CPU inference failed: "+str(cpu_exc)
                else:
                    self.detail += "; CPU inference failed: "+str(exc)
                self.session = None
                self.backend = "CPU neural fallback"
        # Preserve a working renderer if users omit the optional ONNX packages
        # or weights. Cap this fallback worker's Numba thread mask.
        set_num_threads(max(1,min(2,get_num_threads())))
        count=max(1,int(np.mean(samples))) if isinstance(samples,np.ndarray) else samples
        return cpu_fallback_denoise(image,guide,count)


class AsyncDenoiser:
    """One in-flight frame + one latest pending frame; never an unbounded queue."""
    def __init__(self, on_result, on_error):
        self.on_result = on_result
        self.on_error = on_error
        self._condition = threading.Condition()
        self._pending = None
        self._stopping = False
        self._thread = None
        self._inflight = False
        self.dropped = 0

    def idle(self):
        with self._condition:
            return self._pending is None and not self._inflight

    def submit(self, image, guides, samples, revision, epoch, sample_map=None):
        with self._condition:
            if self._stopping:
                return
            # Images/guide buffers are immutable snapshots from the CPU renderer.
            if self._pending is not None: self.dropped += 1
            self._pending = (image,guides,samples,revision,epoch,sample_map)
            if self._thread is None:
                self._thread = threading.Thread(target=self._run,
                    name="RayLab-CNN-inference",daemon=True)
                self._thread.start()
            self._condition.notify()

    def cancel_pending(self):
        with self._condition:
            self._pending = None

    def stop(self):
        with self._condition:
            self._stopping = True
            self._pending = None
            self._condition.notify_all()

    def close(self):
        self.stop()
        if self._thread is not None:
            self._thread.join()

    def _run(self):
        engine = NeuralDenoiser(prefer_gpu=True)
        while True:
            with self._condition:
                while self._pending is None and not self._stopping:
                    self._condition.wait()
                if self._stopping:
                    return
                image,guides,samples,revision,epoch,sample_map = self._pending
                self._pending = None
                self._inflight=True
            started = time.perf_counter()
            try:
                output = engine.infer(image,guides,sample_map if sample_map is not None else samples)
                # ONNX returns the denoised image to host memory. Pack RGB8
                # once here to avoid adding conversion work to the ray tracer.
                rgb = np.ascontiguousarray(np.clip(output*F(255)+F(.5),0,255).astype(np.uint8))
                ms = (time.perf_counter()-started)*1000
                with self._condition:
                    stopping = self._stopping
                if not stopping:
                    self.on_result(rgb, revision, samples, ms, engine.backend,
                                   engine.detail, epoch)
            except Exception as exc:
                with self._condition:
                    stopping = self._stopping
                if not stopping:
                    self.on_error(f"{type(exc).__name__}: {exc}",epoch)
            finally:
                with self._condition:
                    self._inflight=False
                    self._condition.notify_all()


def main():
    # Local diagnostic: python neural_denoiser.py
    # A warm-up pass is excluded from timing (GPU driver/cuDNN initialization).
    rng = np.random.default_rng(4050)
    image = rng.uniform(0,1,(128,192,3)).astype(np.float32)
    guide = np.zeros((128,192,6),np.float32)
    guide[:,:,2] = 1
    guide[:,:,4] = 1.5
    guide[:,:,5] = 1
    engine = NeuralDenoiser()
    out = engine.infer(image,guide,4)
    assert out.shape==image.shape and np.isfinite(out).all()
    times=[]
    for _ in range(5):
        start=time.perf_counter()
        engine.infer(image,guide,4)
        times.append((time.perf_counter()-start)*1000)
    print(engine.backend)
    print(engine.detail)
    print(f"Median warmed 192x128 inference + host transfer: {np.median(times):.2f} ms")


if __name__ == "__main__":
    main()
