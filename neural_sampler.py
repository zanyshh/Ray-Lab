"""RayLab V6 | Learned sampling feedback, independent of display denoising.

The CNN predicts expected absolute RGB error in normalized display space.
It is a *risk score*, not calibrated statistical uncertainty. Variance remains
the primary convergence criterion; learned high-error pixels are kept active.
Only run at checkpoints; never change the radiance sums or exceed max SPP.
"""
from pathlib import Path
import os
import time
import numpy as np
from neural_denoiser import encode_guide

MODEL = Path(__file__).with_name("raylab_uncertainty_fp32.onnx")
DEFAULT_THRESHOLD = 0.020
CHECK_INTERVAL = 4

def input_tensor(image, guides, counts, m2, encoded=None):
    """11 channels: RGB, six geometry guides, log SPP, log luminance SE."""
    h,w=counts.shape
    x=np.empty((1,11,h,w),np.float32)
    x[0,:3]=np.moveaxis(image,-1,0)
    x[0,3:9]=encode_guide(guides) if encoded is None else encoded
    n=np.maximum(counts,1).astype(np.float32)
    x[0,9]=np.log2(n)/np.float32(9)
    se=np.sqrt(np.maximum(m2,0)/(np.maximum(n-1,1)*n))
    x[0,10]=np.clip(np.log1p(np.float32(10)*se)*np.float32(.5),0,1)
    return x

class NeuralSampler:
    """Small ONNX CNN. GPU preferred; CPU ORT fallback; variance-only if absent."""
    def __init__(self,prefer_gpu=True,threshold=DEFAULT_THRESHOLD):
        self.prefer_gpu=prefer_gpu
        self.threshold=float(threshold)
        self.session=None
        self.initialized=False
        self.backend="Not initialized"
        self._guide=None
        self._encoded=None
        self.reset()

    def reset(self):
        self.calls=0;self.ms=0.;self.guarded=0;self.last_map=None;self.last_pass=0
        self._guide=None;self._encoded=None

    def initialize(self):
        if self.initialized:return
        self.initialized=True
        try:
            import onnxruntime as ort
            opts=ort.SessionOptions()
            opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
            opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.add_session_config_entry("session.intra_op.allow_spinning","0")
            opts.add_session_config_entry("session.inter_op.allow_spinning","0")
            opts.log_severity_level=3
            if not MODEL.is_file():raise FileNotFoundError(MODEL)
            if self.prefer_gpu and "CUDAExecutionProvider" in ort.get_available_providers():
                try:
                    if hasattr(ort,"preload_dlls"):ort.preload_dlls()
                except Exception:pass
                try:
                    device=max(0,int(os.environ.get("RAYLAB_CUDA_DEVICE","0")))
                    session=ort.InferenceSession(str(MODEL),sess_options=opts,
                        providers=[("CUDAExecutionProvider",{"device_id":device,"cudnn_conv_algo_search":"HEURISTIC"}),"CPUExecutionProvider"])
                    if "CUDAExecutionProvider" not in session.get_providers():raise RuntimeError("CUDA not active")
                    session.disable_fallback()
                    self.session=session;self.backend="ONNX CUDA FP32";return
                except Exception:pass
            self.session=ort.InferenceSession(str(MODEL),sess_options=opts,providers=["CPUExecutionProvider"])
            self.session.disable_fallback();self.backend="ONNX CPU FP32"
        except Exception as exc:
            self.backend="Variance fallback"
            self.error=str(exc)
            self.session=None

    def predict(self,image,guides,counts,m2):
        self.initialize()
        if self.session is None:return None
        if guides is not self._guide:
            self._guide=guides;self._encoded=encode_guide(guides)
        x=input_tensor(image,guides,counts,m2,self._encoded)
        try:
            y=self.session.run(["error"],{"features":x})[0][0,0]
            if y.shape!=counts.shape or not np.isfinite(y).all():raise ValueError("Invalid uncertainty output")
            return np.ascontiguousarray(np.clip(y,0,1),dtype=np.float32)
        except Exception as exc:
            if "CUDA" in self.backend:
                self.prefer_gpu=False;self.initialized=False;self.session=None
                return self.predict(image,guides,counts,m2)
            self.backend="Variance fallback";self.error=str(exc);self.session=None
            return None

    def checkpoint(self,image,guides,buffers,passes,target,min_spp,relative,absolute,keep):
        """Recalculate statistical OR neural continuation mask at a checkpoint.

        Reactivates previously converged pixels with large learned error.
        Between checkpoints the kernel honors `keep` as a guard. This ensures
        real sample allocation feedback, not just an uncertainty visualization.
        """
        _,counts,mean,m2,active=buffers
        st=time.perf_counter()
        pred=self.predict(image,guides,counts,m2)
        self.ms+=(time.perf_counter()-st)*1000
        self.calls+=1
        self.last_pass=passes
        n=np.maximum(counts,1).astype(np.float32)
        se=np.sqrt(np.maximum(m2,0)/(np.maximum(n-1,1)*n))
        variance_needed=(counts<min_spp)|(counts<2)|(1.96*se>absolute+relative*np.abs(mean))
        if pred is not None:
            self.last_map=pred
            np.greater(pred,self.threshold,out=keep)
            keep &= counts<target
            self.guarded=int(np.count_nonzero(keep & ~variance_needed))
        else:
            # If no learned prediction is available, preserve the original
            # statistical mask (except clear any previous learned guard).
            if not np.any(keep):
                self.guarded=0;self.last_map=None
                return int(np.count_nonzero(active))
            keep.fill(False);self.guarded=0;self.last_map=None
        np.logical_and(variance_needed|keep,counts<target,out=active)
        return int(np.count_nonzero(active))

    def due(self,passes,target,min_spp,remaining):
        return passes<target and passes>=min_spp and (passes==min_spp or passes%CHECK_INTERVAL==0 or remaining==0)

def uncertainty_heatmap(error,threshold):
    """Fixed range 0 to twice selected MAE threshold, black/blue to amber."""
    t=np.clip(error/max(.001,2*threshold),0,1)
    anchors=np.asarray([[12,19,45],[26,75,161],[35,181,167],[233,201,54],[255,75,37]],np.float32)
    q=t*4;i=np.minimum(q.astype(np.int32),3);f=(q-i)[...,None]
    return np.ascontiguousarray((anchors[i]*(1-f)+anchors[i+1]*f).astype(np.uint8))


def main():
    """Hardware/backend diagnostic, including warmed prediction latency."""
    image=np.full((96,128,3),.45,np.float32)
    guide=np.zeros((96,128,6),np.float32);guide[:,:,2]=1
    counts=np.full((96,128),8,np.int32);m2=np.full((96,128),.2,np.float32)
    net=NeuralSampler()
    result=net.predict(image,guide,counts,m2)
    if result is None:
        print("Neural sampler unavailable:",getattr(net,"error",net.backend))
        print("Variance-only fallback will be used.")
        return 1
    st=time.perf_counter()
    for _ in range(10):result=net.predict(image,guide,counts,m2)
    print(f"Learned sampler: {net.backend} | warmed {(time.perf_counter()-st)*100:.2f} ms at 128x96")
    print(f"Predicted RGB error range {result.min():.4f}..{result.max():.4f}")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
