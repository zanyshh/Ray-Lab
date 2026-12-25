"""V6 regression: learned guidance must change actual ray allocation."""
import os,time
import numpy as np
from benchmark import render
from raylab_cpu_fixed import Camera, initial_shapes, scene_arrays, guide_pass, RayLab, apply_oled_theme
from neural_sampler import NeuralSampler, uncertainty_heatmap

def core():
    c=Camera();c.reset(True)
    args=(64,48,c.position,*c.basis(),c.fov,*scene_arrays(initial_shapes(),True),4)
    guide=guide_pass(*args)
    u=render(args,16,False,4,.08,.015,4050)
    a=render(args,16,True,4,.08,.015,4050)
    model=NeuralSampler(False,threshold=.012)
    b=render(args,16,True,4,.08,.015,4050,model,guide)
    assert model.backend=="ONNX CPU FP32", model.backend
    assert model.calls>0 and model.last_map is not None
    assert a[2]<b[2]<=u[2],(a[2],b[2],u[2])
    assert b[1].min()>=4 and b[1].max()<=16
    assert uncertainty_heatmap(model.last_map,.012).shape==(48,64,3)
    b2=render(args,16,True,4,.08,.015,4050,model,guide)
    assert np.array_equal(b[1],b2[1]) and np.array_equal(b[0],b2[0])
    assert np.isfinite(b[0]).all()
    # If ONNX/model is unavailable, learned mode must safely retain variance.
    fallback=NeuralSampler(False);fallback.initialized=True;fallback.backend="Variance fallback"
    f=render(args,16,True,4,.08,.015,4050,fallback,guide)
    assert np.array_equal(f[0],a[0]) and np.array_equal(f[1],a[1])
    print("V6 neural guard actual primary samples: variance",a[2],"neural",b[2],"uniform",u[2],"checks",model.calls,flush=True)
    print("PASS deterministic, bounded, genuine CNN sampling feedback",flush=True)

def ui():
    os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
    from PySide6.QtWidgets import QApplication,QLabel
    app=QApplication([]);apply_oled_theme(app)
    w=RayLab();w.show()
    w.quality.setCurrentIndex(0);w.samples.setValue(16);w.min_spp.setValue(4)
    w.neural_threshold.setValue(.012);w.neural_toggle.setChecked(True)
    w.denoise_toggle.setChecked(False)
    def wait(pred,timeout=120):
        end=time.monotonic()+timeout
        while time.monotonic()<end:
            app.processEvents()
            if pred():return
            time.sleep(.025)
        raise AssertionError(w.status.text())
    def complete():
        s=w.latest_stats
        return s and s['finished'] and s['revision']>=w.minimum_frame_revision and w.latest_rgb_revision==s['revision'] and w.latest_rgb_samples==s['passes']
    try:
        wait(lambda:complete() and w.latest_stats["neural_calls"]>0)
        assert w.latest_stats["neural_backend"]=="ONNX CPU FP32"
        assert w.latest_stats["uncertainty"] is not None
        assert not w.windowIcon().isNull()
        badges=[x for x in w.findChildren(QLabel) if x.accessibleName().startswith("Setting help:")]
        assert len(badges)>=20 and all(x.toolTip() for x in badges)
        w.uncertainty_toggle.setChecked(True);app.processEvents();assert w.heatmap_label.isVisible()
        assert "Predicted RGB" in w.heatmap_label.text()
        w.heatmap_toggle.setChecked(True);app.processEvents();assert not w.uncertainty_toggle.isChecked()
        w.heatmap_toggle.setChecked(False)
        w.neural_toggle.setChecked(False);wait(complete);assert not w.latest_stats["neural"]
        w.neural_toggle.setChecked(True);w.denoise_toggle.setChecked(True)
        wait(lambda:complete() and "CNN · ONNX CPU" in w.backend_label.text())
        assert w.latest_stats["neural"]
        w.grab().save("v6_ui_test.png")
        w.settings_tabs.setCurrentIndex(2);app.processEvents();w.grab().save("v6_render_settings.png")
        w.settings_tabs.setCurrentIndex(0)
        w.toggle_cornell(True);wait(complete)
        print("PASS V6 UI, independent neural and denoiser toggles, map exclusivity, icons and help",flush=True)
    finally:w.close();app.processEvents()

if __name__=="__main__":
    core()
    if "--ui" in __import__("sys").argv:ui()
