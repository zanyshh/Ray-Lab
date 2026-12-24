"""CPU regression tests, including seeded sampling and UI integration."""
import argparse, os, time
import numpy as np
from benchmark import render
from raylab_cpu_fixed import Camera, initial_shapes, scene_arrays, guide_pass, NeuralDenoiser
from performance_monitor import DynamicResolution, PerformanceMonitor, density_heatmap

def core():
    c=Camera();c.reset(True)
    args=(48,32,c.position,*c.basis(),c.fov,*scene_arrays(initial_shapes(),True),3)
    u=render(args,12,False,4,.08,.015,4050)
    a=render(args,12,True,4,.08,.015,4050)
    b=render(args,12,True,4,.08,.015,4050)
    assert u[2]==48*32*12 and 0<a[2]<u[2]
    assert np.array_equal(a[0],b[0]) and np.array_equal(a[1],b[1])
    assert a[1].min()>=4 and a[1].max()<=12
    assert a[3]>=a[2] and a[4]>=0 and np.isfinite(a[0]).all()
    assert density_heatmap(a[1],12).shape==(32,48,3)
    net=NeuralDenoiser(prefer_gpu=False)
    g=guide_pass(*args)
    out=net.infer(a[0],g,a[1])
    assert out.shape==a[0].shape and np.isfinite(out).all()
    assert net.backend.startswith("CNN · ONNX CPU")
    d=DynamicResolution();d.reset(384)
    for _ in range(12):d.observe(100,60,384)
    assert d.width==96
    for _ in range(30):d.observe(2,60,384)
    assert d.width>96 and d.width<=384
    m=PerformanceMonitor()
    for t in [1.,1.1,1.2,1.3]:m.frame(t)
    fps,dt,_=m.values(1.31);assert abs(fps-10)<1e-8 and abs(dt-100)<1e-8
    assert m.values(3)[0]==0
    m.poll();m.close()
    print(f'PASS V5 adaptive deterministic sampling, {100*(1-a[2]/u[2]):.1f}% fewer primary samples, heatmap, CNN sample map, telemetry and DRS')

def ui():
    os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import QTimer
    from raylab_cpu_fixed import RayLab, apply_oled_theme
    app=QApplication([]);apply_oled_theme(app)
    w=RayLab();w.show()
    w.quality.setCurrentIndex(0);w.samples.setValue(12);w.min_spp.setValue(4)
    w.denoise_toggle.setChecked(True)
    def wait(pred, timeout=90):
        until=time.monotonic()+timeout
        while time.monotonic()<until:
            app.processEvents()
            if pred():return
            time.sleep(.025)
        raise AssertionError(w.status.text())
    def complete():
        s=w.latest_stats
        return s and s['finished'] and s['revision']>=w.minimum_frame_revision and w.latest_rgb_revision==s['revision']
    try:
        wait(lambda:complete() and 'CNN · ONNX CPU' in w.backend_label.text())
        assert w.latest_stats['primary_samples']>0
        w.overlay_changed(True);assert w.viewport.overlay_enabled
        w.heatmap_toggle.setChecked(True);app.processEvents()
        assert w.heatmap_label.isVisible()
        w.heatmap_toggle.setChecked(False)
        rev=w.revision
        w.denoise_toggle.setChecked(False)
        wait(lambda:'Off' in w.backend_label.text())
        assert w.revision==rev
        w.toggle_cornell(True);wait(complete)
        assert w.cornell
        w.apply_preset('Ultra Performance');wait(complete)
        assert w.samples.value()==8 and w.dynamic_toggle.isChecked()
        print('PASS V5 offscreen UI: progressive CNN, overlay, heatmap, toggles, Cornell, preset')
    finally:
        w.close();app.processEvents()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--ui',action='store_true');a=p.parse_args()
    core()
    if a.ui:ui()
