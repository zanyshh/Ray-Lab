"""Reproduce the compact V6 learned error predictor (development only).
Requires onnx in addition to runtime requirements. No PyTorch needed.

Training: deterministic randomized RayLab scenes; low SPP snapshots incl.
variance-adaptive counts; independent high-SPP reference. Two-layer CNN:
11 -> 12 (3x3) -> 1 (1x1), ReLU; squared loss on log(1+20*absolute RGB error).
Weights are learned with NumPy mini-batch Adam. Export dynamic ONNX FP32.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numba import set_num_threads
from raylab_cpu_fixed import Camera,initial_shapes,scene_arrays,sampling_buffers,adaptive_pass,display_adaptive,guide_pass,F
from neural_sampler import input_tensor

def scene(index,w,h):
    rng=np.random.default_rng(index+7139)
    cornell=index%2==1
    cam=Camera();cam.reset(cornell)
    cam.position+=rng.uniform(-.25,.25,3).astype(np.float32)
    cam.yaw+=rng.uniform(-.07,.07)
    shapes=initial_shapes()
    for s in shapes:
        s.color=list(rng.uniform(.12,.92,3));s.roughness=float(rng.uniform(.12,1))
        s.position[0]+=float(rng.uniform(-.22,.22));s.position[2]+=float(rng.uniform(-.25,.25))
    if index%3==0:
        shapes[1].emission_enabled=True;shapes[1].emission_strength=float(rng.uniform(3,20))
    return (w,h,cam.position,*cam.basis(),cam.fov,*scene_arrays(shapes,cornell),4)

def patches(x):
    x=np.pad(x[0],((0,0),(1,1),(1,1)),mode="constant")
    return sliding_window_view(x,(3,3),axis=(1,2)).transpose(1,2,0,3,4).reshape(-1,99).copy()

def dataset(indices,w,h,ref_spp):
    xx=[];yy=[]
    for i in indices:
        args=scene(i,w,h);guide=guide_pass(*args)
        ref=sampling_buffers(w,h)
        for p in range(ref_spp):
            adaptive_pass(*ref,False,ref_spp,F(.08),F(.015),90000+i,p,*args)
        truth=display_adaptive(ref[0],ref[1])
        for adaptive in (False,True):
            b=sampling_buffers(w,h)
            for p in range(32):
                # Adaptive=true records Welford stats. Disable convergence for uniform data.
                adaptive_pass(*b,True,4 if adaptive else 999,F(.08),F(.015),1000+i,p,*args)
                if p+1 in (4,8,16,32):
                    image=display_adaptive(b[0],b[1])
                    xx.append(patches(input_tensor(image,guide,b[1],b[3])))
                    yy.append(np.mean(np.abs(image-truth),axis=2).reshape(-1,1))
        print("scene",i,"generated",flush=True)
    return np.concatenate(xx).astype(np.float32),np.concatenate(yy).astype(np.float32)

def main():
    p=argparse.ArgumentParser();p.add_argument('--train-scenes',type=int,default=12);p.add_argument('--test-scenes',type=int,default=4);p.add_argument('--width',type=int,default=56);p.add_argument('--height',type=int,default=40);p.add_argument('--reference-spp',type=int,default=128);p.add_argument('--steps',type=int,default=1600);p.add_argument('--threads',type=int,default=4);a=p.parse_args()
    set_num_threads(a.threads)
    x,y=dataset(range(a.train_scenes),a.width,a.height,a.reference_spp)
    xt,yt=dataset(range(100,100+a.test_scenes),a.width,a.height,a.reference_spp)
    rng=np.random.default_rng(604050)
    target=np.log1p(20*y)
    w1=(rng.normal(0,.06,(99,12))).astype(np.float32);b1=np.zeros((1,12),np.float32)
    w2=(rng.normal(0,.06,(12,1))).astype(np.float32);b2=np.array([[.3]],np.float32)
    params=[w1,b1,w2,b2];m=[np.zeros_like(z) for z in params];v=[np.zeros_like(z) for z in params]
    for step in range(1,a.steps+1):
        ix=rng.integers(0,len(x),512);batch=x[ix];t=target[ix]
        h=batch@w1+b1;relu=np.maximum(h,0);out=relu@w2+b2
        d=(out-t)*(2/len(ix));dh=(d@w2.T)*(h>0)
        gs=[batch.T@dh,dh.sum(0,keepdims=True),relu.T@d,d.sum(0,keepdims=True)]
        lr=np.float32(.002 if step<a.steps*.75 else .0007)
        for j,(z,g) in enumerate(zip(params,gs)):
            m[j]=.9*m[j]+.1*g;v[j]=.999*v[j]+.001*g*g
            z-=lr*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
        if step%400==0:print("step",step,"loss",float(np.mean((out-t)**2)),flush=True)
    def predict(z):return np.clip(np.expm1(np.clip(np.maximum(z@w1+b1,0)@w2+b2,0,np.log(21)))/20,0,1)
    pred=predict(xt)
    baseline=float(y.mean());stats=dict(train_scenes=a.train_scenes,held_out_scenes=a.test_scenes,width=a.width,height=a.height,reference_spp=a.reference_spp,training_examples=len(x),test_examples=len(xt),parameters=sum(z.size for z in params),steps=a.steps,held_out_mae=float(np.mean(abs(pred-yt))),constant_mean_baseline_mae=float(np.mean(abs(baseline-yt))),held_out_correlation=float(np.corrcoef(pred.ravel(),yt.ravel())[0,1]),target_mean=float(yt.mean()),prediction_mean=float(pred.mean()))
    # ONNX Conv uses channel-first cross-correlation, matching flattened patches.
    import onnx
    from onnx import helper as H,numpy_helper as N,TensorProto as T
    init=[N.from_array(w1.T.reshape(12,11,3,3),'w1'),N.from_array(b1.ravel(),'b1'),N.from_array(w2.T.reshape(1,12,1,1),'w2'),N.from_array(b2.ravel(),'b2'),N.from_array(np.array(0,np.float32),'zero'),N.from_array(np.array(np.log(21),np.float32),'maxlog'),N.from_array(np.array(1,np.float32),'one'),N.from_array(np.array(20,np.float32),'twenty')]
    nodes=[H.make_node('Conv',['features','w1','b1'],['h'],pads=[1,1,1,1]),H.make_node('Relu',['h'],['a']),H.make_node('Conv',['a','w2','b2'],['logerr']),H.make_node('Clip',['logerr','zero','maxlog'],['logclip']),H.make_node('Exp',['logclip'],['exp']),H.make_node('Sub',['exp','one'],['sub']),H.make_node('Div',['sub','twenty'],['error'])]
    graph=H.make_graph(nodes,'RayLabLearnedError', [H.make_tensor_value_info('features',T.FLOAT,[1,11,'H','W'])],[H.make_tensor_value_info('error',T.FLOAT,[1,1,'H','W'])],init)
    model=H.make_model(graph,opset_imports=[H.make_opsetid('',13)],ir_version=8,producer_name='RayLab V6')
    onnx.checker.check_model(model);onnx.save(model,'raylab_uncertainty_fp32.onnx')
    import onnxruntime as ort
    opt=ort.SessionOptions();opt.intra_op_num_threads=1
    session=ort.InferenceSession('raylab_uncertainty_fp32.onnx',sess_options=opt,providers=['CPUExecutionProvider'])
    sample=rng.normal(0,.25,(1,11,15,19)).astype(np.float32)
    err=session.run(None,{'features':sample})[0].reshape(-1,1)
    stats['export_max_abs_error']=float(np.max(abs(err-predict(patches(sample)))))
    assert stats['export_max_abs_error']<1e-5
    Path('uncertainty_training.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats,flush=True)
if __name__=='__main__':main()
