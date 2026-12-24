"""Non-blocking performance telemetry, sample-density color map and DRS."""
import os, time, math
from collections import deque
import numpy as np

PRESETS = {
    "Ultra Performance": (0,8,2,True,True,60),
    "Performance": (0,16,3,True,True,60),
    "Balanced": (1,32,4,True,True,30),
    "Quality": (2,64,6,True,True,30),
    "Ultra Quality": (3,128,8,True,False,30),
}


class PerformanceMonitor:
    def __init__(self):
        self.frames=deque(maxlen=180)
        self.intervals=deque(maxlen=100)
        self.last=None
        self.cpu=None;self.rss=None;self.gpu=None;self.vram=None;self.gpu_name=None
        self._ps=None;self._process=None;self._nv=None;self._handle=None
        try:
            import psutil
            self._ps=psutil;self._process=psutil.Process();psutil.cpu_percent(None)
        except Exception: pass
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nv=pynvml
            self._handle=pynvml.nvmlDeviceGetHandleByIndex(max(0,int(os.environ.get("RAYLAB_CUDA_DEVICE","0"))))
            name=pynvml.nvmlDeviceGetName(self._handle)
            self.gpu_name=name.decode() if isinstance(name,bytes) else str(name)
        except Exception: pass

    def frame(self,now=None):
        t=time.perf_counter() if now is None else now
        if self.last is not None and 0<t-self.last<1.5:self.intervals.append((t-self.last)*1000)
        self.last=t;self.frames.append(t)

    def values(self,now=None):
        t=time.perf_counter() if now is None else now
        while self.frames and self.frames[0]<t-1.0:self.frames.popleft()
        fps=(len(self.frames)-1)/(self.frames[-1]-self.frames[0]) if len(self.frames)>=2 and t-self.frames[-1]<.5 else 0.0
        return fps,(self.intervals[-1] if self.intervals and fps else None),list(self.intervals)

    def poll(self):
        if self._ps:
            try:
                self.cpu=self._ps.cpu_percent(None)
                self.rss=self._process.memory_info().rss/1048576
            except Exception: pass
        if self._handle is not None:
            try:
                self.gpu=self._nv.nvmlDeviceGetUtilizationRates(self._handle).gpu
                m=self._nv.nvmlDeviceGetMemoryInfo(self._handle)
                self.vram=(m.used/1048576,m.total/1048576)
            except Exception:
                self.gpu=None;self.vram=None

    def close(self):
        if self._nv:
            try:self._nv.nvmlShutdown()
            except Exception:pass


class DynamicResolution:
    """Stable, hysteretic moving-preview width controller (stationary is full quality)."""
    def __init__(self):
        self.width=160
        self.ema=None

    def reset(self,cap):
        self.width=min(160,cap);self.ema=None

    def observe(self,ms,target_fps,cap):
        if not math.isfinite(ms) or ms<=0 or ms>1000:return self.width
        self.ema=ms if self.ema is None else .8*self.ema+.2*ms
        budget=1000/max(1,target_fps)*.85
        if .82*budget<self.ema<1.15*budget:return self.width
        ratio=max(.75,min(1.20,math.sqrt(budget/self.ema)))
        proposed=int(round(self.width*ratio/16))*16
        self.width=max(min(96,cap),min(cap,proposed))
        return self.width


def density_heatmap(counts,max_spp):
    """Fixed 0..configured maximum scale across passes; blue→cyan→yellow→red."""
    t=np.clip(counts.astype(np.float32)/max(1,max_spp),0,1)
    anchors=np.array([[12,28,107],[0,157,231],[38,211,128],[255,214,40],[244,56,27]],np.float32)
    v=t*4
    idx=np.minimum(v.astype(np.int32),3)
    f=(v-idx)[...,None]
    return np.ascontiguousarray((anchors[idx]*(1-f)+anchors[idx+1]*f).astype(np.uint8))
