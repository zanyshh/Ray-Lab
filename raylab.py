"""RayLab V5 — adaptive FP32 BVH CPU path tracer with asynchronous CUDA CNN.

Install (Windows RTX): py -m pip install -r requirements-gpu.txt
Run:                py raylab_cpu_fixed.py
Renderer checks:    py raylab_cpu_fixed.py --self-test

Click the viewport to control the camera. WASD moves, Shift sprints,
Space/Ctrl rises/descends, RMB toggles mouse-look, Esc releases it.
Cornell box switches the environment, not the editable objects.
Select an object to set roughness, color, emission toggle and emission strength.
Neural denoising uses an optional CUDA/ONNX Runtime CNN in neural_denoiser.py.
The two ONNX model files must accompany this script; no network inference.
"""

import math
import os
from pathlib import Path
import sys
import threading
import time
from dataclasses import dataclass, field

import numpy as np
from numba import njit, prange
from performance_monitor import PerformanceMonitor, DynamicResolution, density_heatmap, PRESETS
try:
    from neural_denoiser import AsyncDenoiser, NeuralDenoiser, cpu_fallback_denoise
except ModuleNotFoundError as exc:
    if exc.name=="neural_denoiser":
        raise SystemExit("RayLab requires neural_denoiser.py beside this script. Extract the complete RayLab ZIP first.") from exc
    raise

from PySide6.QtCore import QEvent, QPoint, QRect, Qt, QThread, QTimer, Signal, QProcess
from PySide6.QtGui import QColor, QCursor, QIcon, QImage, QPainter, QPalette, QPixmap, QKeySequence, QShortcut, QFont
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QColorDialog, QComboBox, QDoubleSpinBox,
    QFormLayout, QGroupBox, QHBoxLayout, QLabel, QListWidget, QMainWindow, QFileDialog, QMessageBox,
    QPushButton, QScrollArea, QSlider, QSpinBox, QVBoxLayout, QWidget,
)


# ----------------------- CPU ray tracer / flat BVH -----------------------
SPHERE, PLANE, BOX = 0, 1, 2
F = np.float32
ZERO, ONE, TWO, HALF = F(0), F(1), F(2), F(0.5)
EPS, INF, TINY = F(1e-4), F(1e30), F(1e-12)
PI, TAU, INV_PI = F(math.pi), F(2*math.pi), F(1/math.pi)
RAY_OFFSET = F(4e-4)
SHADOW_OFFSET = F(8e-4)


def build_bvh(types, positions, sizes, rotations):
    """Build a compact, preorder, stackless BVH of finite primitives.

    Nodes: [first primitive, primitive count, escape index]. An internal
    node has count=0; its left child follows immediately. The escape index
    jumps over both children. Infinite planes are intersected separately.
    Rebuild only when a scene snapshot changes, not for camera movement.
    """
    types = np.ascontiguousarray(types, dtype=np.int32)
    positions = np.ascontiguousarray(positions, dtype=np.float32)
    sizes = np.ascontiguousarray(sizes, dtype=np.float32)
    rotations = np.ascontiguousarray(rotations, dtype=np.float32)
    cs = np.ascontiguousarray(np.column_stack((np.cos(rotations), np.sin(rotations))), dtype=np.float32)
    finite = np.flatnonzero(types != PLANE).astype(np.int32)
    planes = np.flatnonzero(types == PLANE).astype(np.int32)
    ext = sizes.copy()
    # A rotated cube's world-space AABB must enclose all of its corners.
    boxes = types == BOX
    ext[boxes, 0] = np.abs(cs[boxes,0])*sizes[boxes,0] + np.abs(cs[boxes,1])*sizes[boxes,2]
    ext[boxes, 2] = np.abs(cs[boxes,1])*sizes[boxes,0] + np.abs(cs[boxes,0])*sizes[boxes,2]
    spheres = types == SPHERE
    ext[spheres] = sizes[spheres,0,None]
    low = positions - ext - F(0.00005)
    high = positions + ext + F(0.00005)
    bounds, nodes, order = [], [], []

    def build(indices):
        node = len(nodes)
        nodes.append([0, 0, 0])
        bounds.append(np.concatenate((low[indices].min(axis=0), high[indices].max(axis=0))))
        if len(indices) <= 3:
            first = len(order)
            order.extend(int(i) for i in indices)
            nodes[node] = [first, len(indices), node+1]
            return
        centroids = positions[indices]
        axis = int(np.argmax(np.ptp(centroids, axis=0)))
        ordered = indices[np.argsort(centroids[:,axis], kind="stable")]
        middle = len(ordered)//2
        build(ordered[:middle])
        build(ordered[middle:])
        nodes[node][2] = len(nodes)

    if finite.size:
        build(finite)
    return (np.asarray(bounds, np.float32).reshape(-1,6),
            np.asarray(nodes, np.int32).reshape(-1,3),
            np.asarray(order, np.int32), planes, cs)


@njit(cache=True, inline="always", fastmath=True)
def norm3(x, y, z):
    length2 = x*x+y*y+z*z
    if length2 < TINY:
        return ZERO, ZERO, ONE
    inv = ONE/math.sqrt(length2)
    return x*inv, y*inv, z*inv


@njit(cache=True, inline="always")
def rand32():
    return F(np.random.random())


@njit(cache=True, inline="always", fastmath=True)
def sphere_scalar(ox,oy,oz,dx,dy,dz,cx,cy,cz,r):
    x,y,z = ox-cx,oy-cy,oz-cz
    b = x*dx+y*dy+z*dz
    q = x*x+y*y+z*z-r*r
    disc = b*b-q
    if disc < ZERO:
        return INF,ZERO,ZERO,ZERO
    root = math.sqrt(disc)
    t = -b-root
    if t <= EPS:
        t = -b+root
    if t <= EPS:
        return INF,ZERO,ZERO,ZERO
    inv = ONE/r
    return t,(x+t*dx)*inv,(y+t*dy)*inv,(z+t*dz)*inv


@njit(cache=True, fastmath=True)
def box_scalar(ox,oy,oz,dx,dy,dz,hx,hy,hz):
    # Slabs with exact face normals (handles inside and parallel rays).
    near,far = -INF,INF
    na,fa = -1,-1
    ns,fs = ZERO,ZERO
    origins=(ox,oy,oz); directions=(dx,dy,dz); sizes=(hx,hy,hz)
    for axis in range(3):
        o,d,h = origins[axis],directions[axis],sizes[axis]
        if abs(d) < TINY:
            if o < -h or o > h:
                return INF,ZERO,ZERO,ZERO
            continue
        a,b=(-h-o)/d,(h-o)/d
        sa,sb=-ONE,ONE
        if a>b:
            a,b=b,a;sa,sb=sb,sa
        if a>near:
            near,na,ns=a,axis,sa
        if b<far:
            far,fa,fs=b,axis,sb
        if near>far:
            return INF,ZERO,ZERO,ZERO
    if near>EPS and na>=0:
        t,ax,sign=near,na,ns
    elif far>EPS and fa>=0:
        t,ax,sign=far,fa,fs
    else:
        return INF,ZERO,ZERO,ZERO
    return t,sign if ax==0 else ZERO,sign if ax==1 else ZERO,sign if ax==2 else ZERO


@njit(cache=True, fastmath=True, inline="always")
def primitive_hit(i,ox,oy,oz,dx,dy,dz,types,pos,sizes,cs):
    cx,cy,cz=pos[i,0],pos[i,1],pos[i,2]
    if types[i]==SPHERE:
        return sphere_scalar(ox,oy,oz,dx,dy,dz,cx,cy,cz,sizes[i,0])
    x,y,z=ox-cx,oy-cy,oz-cz
    c,s=cs[i,0],cs[i,1]
    if abs(s)<TINY and c>ZERO:
        return box_scalar(x,y,z,dx,dy,dz,sizes[i,0],sizes[i,1],sizes[i,2])
    t,nx,ny,nz=box_scalar(c*x-s*z,y,s*x+c*z,c*dx-s*dz,dy,s*dx+c*dz,
                           sizes[i,0],sizes[i,1],sizes[i,2])
    return t,c*nx+s*nz,ny,-s*nx+c*nz


@njit(cache=True, fastmath=True, inline="always")
def aabb_hit(node, ox,oy,oz, dx,dy,dz, ix,iy,iz, bounds,limit):
    # Reciprocal direction is shared by every node on a ray.
    a,b=EPS,limit
    if abs(dx)<TINY:
        if ox<bounds[node,0] or ox>bounds[node,3]: return False
    else:
        x=(bounds[node,0]-ox)*ix; y=(bounds[node,3]-ox)*ix
        a=max(a,min(x,y)); b=min(b,max(x,y))
        if a>b: return False
    if abs(dy)<TINY:
        if oy<bounds[node,1] or oy>bounds[node,4]: return False
    else:
        x=(bounds[node,1]-oy)*iy; y=(bounds[node,4]-oy)*iy
        a=max(a,min(x,y)); b=min(b,max(x,y))
        if a>b: return False
    if abs(dz)<TINY:
        if oz<bounds[node,2] or oz>bounds[node,5]: return False
    else:
        x=(bounds[node,2]-oz)*iz; y=(bounds[node,5]-oz)*iz
        a=max(a,min(x,y)); b=min(b,max(x,y))
    return a<=b


@njit(cache=True, fastmath=True)
def intersect_bvh(ox,oy,oz,dx,dy,dz,types,pos,sizes,bounds,nodes,order,planes,cs,
                  limit=INF, any_hit=False):
    closest=limit
    hit=-1
    nx,ny,nz=ZERO,ZERO,ZERO
    # Plane is unbounded; test it once, allowing its hit distance to prune BVH.
    if abs(dy)>=TINY:
        invy=ONE/dy
        for k in range(len(planes)):
            i=planes[k];t=(pos[i,1]-oy)*invy
            if EPS<t and (t<closest or (not any_hit and t==closest and hit>=0 and i<hit)):
                if any_hit:
                    return t,i,ZERO,ONE,ZERO
                closest,hit,nx,ny,nz=t,i,ZERO,ONE,ZERO
    ix=ONE/dx if abs(dx)>=TINY else ZERO
    iy=ONE/dy if abs(dy)>=TINY else ZERO
    iz=ONE/dz if abs(dz)>=TINY else ZERO
    node=0
    while node<len(nodes):
        if not aabb_hit(node,ox,oy,oz,dx,dy,dz,ix,iy,iz,bounds,closest):
            node=nodes[node,2]
            continue
        count=nodes[node,1]
        if count==0:
            node+=1
            continue
        first=nodes[node,0]
        for k in range(first,first+count):
            i=order[k]
            t,x,y,z=primitive_hit(i,ox,oy,oz,dx,dy,dz,types,pos,sizes,cs)
            if EPS<t and (t<closest or (not any_hit and t==closest and hit>=0 and i<hit)):
                if any_hit:
                    return t,i,x,y,z
                closest,hit,nx,ny,nz=t,i,x,y,z
        node=nodes[node,2]
    return closest,hit,nx,ny,nz


# Compatibility helpers for tests and small external experiments. The hot
# rendering path never creates these arrays or recomputes box trigonometry.
def normalize(v):
    return np.asarray(norm3(*np.asarray(v,np.float32)),np.float32)


def sphere_hit(ro,rd,center,radius):
    t,x,y,z=sphere_scalar(*np.asarray(ro,np.float32),*np.asarray(rd,np.float32),
                         *np.asarray(center,np.float32),F(radius))
    return t,np.array([x,y,z],np.float32)


def box_hit(ro,rd,center,half_size):
    t,x,y,z=box_scalar(*(np.asarray(ro,np.float32)-np.asarray(center,np.float32)),
                       *np.asarray(rd,np.float32),*np.asarray(half_size,np.float32))
    return t,np.array([x,y,z],np.float32)


def oriented_box_hit(ro,rd,center,half_size,yaw):
    ts=np.array([BOX],np.int32)
    p=np.asarray([center],np.float32);s=np.asarray([half_size],np.float32)
    cs=np.array([[math.cos(yaw),math.sin(yaw)]],np.float32)
    t,x,y,z=primitive_hit(0,*np.asarray(ro,np.float32),*np.asarray(rd,np.float32),ts,p,s,cs)
    return t,np.array([x,y,z],np.float32)


@njit(cache=True, inline="always", fastmath=True)
def basis_sample(nx,ny,nz,x,y,z):
    # Tangent frame and sampled vector, entirely scalar.
    if abs(ny)>F(.95):
        tx,ty,tz=norm3(ZERO,-nz,ny)
    else:
        tx,ty,tz=norm3(nz,ZERO,-nx)
    bx,by,bz=ny*tz-nz*ty,nz*tx-nx*tz,nx*ty-ny*tx
    return norm3(tx*x+bx*y+nx*z,ty*x+by*y+ny*z,tz*x+bz*y+nz*z)


@njit(cache=True, inline="always", fastmath=True)
def cosine_scalar(nx,ny,nz):
    angle=TAU*rand32(); r2=rand32(); r=math.sqrt(r2)
    return basis_sample(nx,ny,nz,r*math.cos(angle),r*math.sin(angle),
                        math.sqrt(max(ZERO,ONE-r2)))


@njit(cache=True, fastmath=True)
def glossy_scalar(rx,ry,rz,nx,ny,nz,roughness):
    if roughness<=EPS:
        return rx,ry,rz
    exponent=max(ONE,TWO/(roughness*roughness)-TWO)
    z=rand32()**(ONE/(exponent+ONE))
    angle=TAU*rand32();r=math.sqrt(max(ZERO,ONE-z*z))
    dx,dy,dz=basis_sample(rx,ry,rz,r*math.cos(angle),r*math.sin(angle),z)
    d=dx*nx+dy*ny+dz*nz
    if d<ZERO:
        d*=TWO
        return norm3(dx-d*nx,dy-d*ny,dz-d*nz)
    return dx,dy,dz


def glossy_direction(reflection,normal,roughness):
    return np.asarray(glossy_scalar(*np.asarray(reflection,np.float32),
                                   *np.asarray(normal,np.float32),F(roughness)),np.float32)


@njit(cache=True, fastmath=True)
def sample_emitter_scalar(i,types,pos,sizes,cs,ceiling):
    cx,cy,cz=pos[i,0],pos[i,1],pos[i,2]
    hx,hy,hz=sizes[i,0],sizes[i,1],sizes[i,2]
    if ceiling:
        return (cx+(TWO*rand32()-ONE)*hx,cy-hy,cz+(TWO*rand32()-ONE)*hz,
                ZERO,-ONE,ZERO,F(4)*hx*hz)
    if types[i]==SPHERE:
        y=TWO*rand32()-ONE
        angle=TAU*rand32();r=math.sqrt(max(ZERO,ONE-y*y))
        x,z=r*math.cos(angle),r*math.sin(angle)
        return cx+x*hx,cy+y*hx,cz+z*hx,x,y,z,F(4)*PI*hx*hx
    ax,ay,az=hy*hz,hx*hz,hx*hy
    total=ax+ay+az;pick=rand32()*total
    sign=-ONE if rand32()<HALF else ONE
    x,y,z=(TWO*rand32()-ONE)*hx,(TWO*rand32()-ONE)*hy,(TWO*rand32()-ONE)*hz
    nx,ny,nz=ZERO,ZERO,ZERO
    if pick<ax:
        x=sign*hx;nx=sign
    elif pick<ax+ay:
        y=sign*hy;ny=sign
    else:
        z=sign*hz;nz=sign
    c,s=cs[i,0],cs[i,1]
    return cx+c*x+s*z,cy+y,cz-s*x+c*z,c*nx+s*nz,ny,-s*nx+c*nz,F(8)*total


@njit(cache=True, fastmath=True)
def trace_scalar(ox,oy,oz,dx,dy,dz,types,pos,sizes,colors,roughness,emission,
                 light_indices,cornell,bounds,nodes,order,planes,cs,depth):
    rr,rg,rb=ZERO,ZERO,ZERO
    tr,tg,tb=ONE,ONE,ONE
    specular=True
    nlights=len(light_indices)
    path_rays=0; shadow_rays=0
    for bounce in range(depth):
        path_rays+=1
        t,i,nx,ny,nz=intersect_bvh(ox,oy,oz,dx,dy,dz,types,pos,sizes,bounds,nodes,order,planes,cs)
        if i<0:
            if not cornell:
                sky=HALF*(dy+ONE)
                rr+=tr*(F(.13)+F(.35)*sky)
                rg+=tg*(F(.16)+F(.46)*sky)
                rb+=tb*(F(.20)+F(.62)*sky)
            break
        cr,cg,cb=colors[i,0],colors[i,1],colors[i,2]
        power=emission[i]
        if power>ZERO:
            if specular:
                rr+=tr*cr*power;rg+=tg*cg*power;rb+=tb*cb*power
            break
        if nx*dx+ny*dy+nz*dz>ZERO:
            nx,ny,nz=-nx,-ny,-nz
        ox+=t*dx+nx*RAY_OFFSET
        oy+=t*dy+ny*RAY_OFFSET
        oz+=t*dz+nz*RAY_OFFSET
        diffuse=roughness[i]
        if diffuse>ZERO and nlights>0:
            light=light_indices[min(nlights-1,int(rand32()*F(nlights)))]
            lx,ly,lz,lnx,lny,lnz,area=sample_emitter_scalar(light,types,pos,sizes,cs,light==len(types)-1)
            vx,vy,vz=lx-ox,ly-oy,lz-oz
            dist2=vx*vx+vy*vy+vz*vz
            if dist2>EPS:
                distance=math.sqrt(dist2); inv=ONE/distance
                vx*=inv;vy*=inv;vz*=inv
                sc=nx*vx+ny*vy+nz*vz
                lc=-(lnx*vx+lny*vy+lnz*vz)
                if sc>ZERO and lc>ZERO:
                    shadow_rays+=1
                    _,blocker,_,_,_=intersect_bvh(ox,oy,oz,vx,vy,vz,types,pos,sizes,
                                         bounds,nodes,order,planes,cs,distance-SHADOW_OFFSET,True)
                    if blocker<0:
                        factor=diffuse*emission[light]*area*F(nlights)*sc*lc*INV_PI/dist2
                        rr+=tr*cr*colors[light,0]*factor
                        rg+=tg*cg*colors[light,1]*factor
                        rb+=tb*cb*colors[light,2]*factor
        # Further bounces cannot contribute when the maximum depth is reached.
        if bounce+1>=depth: break
        tr*=cr;tg*=cg;tb*=cb
        if rand32()<diffuse:
            dx,dy,dz=cosine_scalar(nx,ny,nz);specular=False
        else:
            d=TWO*(dx*nx+dy*ny+dz*nz)
            rx,ry,rz=norm3(dx-d*nx,dy-d*ny,dz-d*nz)
            dx,dy,dz=glossy_scalar(rx,ry,rz,nx,ny,nz,diffuse);specular=True
        if bounce>=2:
            keep=min(F(.95),max(F(.05),tr,tg,tb))
            if rand32()>=keep: break
            inv=ONE/keep;tr*=inv;tg*=inv;tb*=inv
    return rr,rg,rb,path_rays,shadow_rays


def trace(ro,rd,types,positions,sizes,rotations,colors,roughness,emission,
          light_indices,cornell,depth):
    # Legacy public helper; the compiled renderer uses the cached BVH directly.
    p=np.asarray(positions,np.float32);s=np.asarray(sizes,np.float32)
    tree=build_bvh(types,p,s,rotations)
    result=trace_scalar(*np.asarray(ro,np.float32),*np.asarray(rd,np.float32),
                        np.asarray(types,np.int32),p,s,np.asarray(colors,np.float32),
                        np.asarray(roughness,np.float32),np.asarray(emission,np.float32),
                        np.asarray(light_indices,np.int32),cornell,*tree,depth)
    return np.asarray(result[:3],np.float32)


@njit(cache=True, parallel=True, nogil=True, fastmath=True)
def render_accumulate(output,width,height,eye,forward,right,up,fov,types,positions,
                sizes,rotations,colors,roughness,emission,light_indices,
                cornell,bounds,nodes,order,planes,cs,depth):
    # Accumulate one sample per pixel directly in an existing FP32 buffer;
    # eliminates per-pass frame allocation and FP64 promotion.
    scale=math.tan(F(fov)*F(math.pi/360))
    sx=TWO/F(width)*scale*(F(width)/F(height))
    sy=TWO/F(height)*scale
    half_aspect=scale*F(width)/F(height)
    ox,oy,oz=eye[0],eye[1],eye[2]
    for y in prange(height):
        fy=F(y)
        for x in range(width):
            u=(F(x)+rand32())*sx-half_aspect
            v=scale-(fy+rand32())*sy
            dx,dy,dz=norm3(forward[0]+u*right[0]+v*up[0],
                           forward[1]+u*right[1]+v*up[1],
                           forward[2]+u*right[2]+v*up[2])
            r,g,b,_,_=trace_scalar(ox,oy,oz,dx,dy,dz,types,positions,sizes,colors,roughness,
                             emission,light_indices,cornell,bounds,nodes,order,planes,cs,depth)
            output[y,x,0]+=r;output[y,x,1]+=g;output[y,x,2]+=b


# ----------------- variance-based adaptive sample allocation ----------------
@njit(cache=True, parallel=True, nogil=True, fastmath=True)
def adaptive_pass(output,counts,mean,m2,active,adaptive,min_spp,relative,absolute,
                  seed,pass_index,width,height,eye,forward,right,up,fov,types,
                  positions,sizes,rotations,colors,roughness,emission,light_indices,
                  cornell,bounds,nodes,order,planes,cs,depth):
    """One pass over active pixels. Welford luminance variance; 95% SE heuristic.
    Seed each scanline/pass independently for repeatable CPU experiments.
    """
    scale=math.tan(F(fov)*F(math.pi/360))
    sx=TWO*scale/F(height); sy=sx
    half_aspect=scale*F(width)/F(height)
    ox,oy,oz=eye[0],eye[1],eye[2]
    primary=0; path_total=0; shadow_total=0; remaining=0
    for y in prange(height):
        # Deterministic independent row streams, regardless of thread scheduling.
        np.random.seed(np.uint32((np.uint64(seed)+np.uint64(pass_index)*np.uint64(0x9E3779B9)+np.uint64(y)*np.uint64(0x85EBCA6B)) & np.uint64(0xFFFFFFFF)))
        fy=F(y)
        for x in range(width):
            if adaptive and not active[y,x]:
                continue
            u=(F(x)+rand32())*sx-half_aspect
            v=scale-(fy+rand32())*sy
            dx,dy,dz=norm3(forward[0]+u*right[0]+v*up[0],
                          forward[1]+u*right[1]+v*up[1],
                          forward[2]+u*right[2]+v*up[2])
            r,g,b,pr,sr=trace_scalar(ox,oy,oz,dx,dy,dz,types,positions,sizes,colors,
                             roughness,emission,light_indices,cornell,bounds,nodes,order,planes,cs,depth)
            output[y,x,0]+=r;output[y,x,1]+=g;output[y,x,2]+=b
            n=counts[y,x]+1;counts[y,x]=n
            primary+=1;path_total+=pr;shadow_total+=sr
            if adaptive:
                # Linear-radiance luminance. Stable online sample variance.
                lum=F(.2126)*r+F(.7152)*g+F(.0722)*b
                delta=lum-mean[y,x];mean[y,x]+=delta/F(n)
                m2[y,x]+=delta*(lum-mean[y,x])
                # Check every two samples. Minimum budget avoids early
                # termination; even this heuristic can miss rare light events.
                if n>=min_spp and n>1 and n%2==0:
                    se=math.sqrt(max(ZERO,m2[y,x])/F(n-1)/F(n))
                    if F(1.96)*se<=absolute+relative*abs(mean[y,x]):
                        active[y,x]=False
                if active[y,x]: remaining+=1
            else:
                remaining+=1
    return primary,path_total,shadow_total,remaining


def sampling_buffers(width,height):
    return (np.zeros((height,width,3),np.float32),
            np.zeros((height,width),np.int32),
            np.zeros((height,width),np.float32),
            np.zeros((height,width),np.float32),
            np.ones((height,width),np.bool_))


@njit(cache=True,parallel=True,nogil=True,fastmath=True)
def display_adaptive(output,counts):
    h,w=counts.shape
    out=np.empty((h,w,3),np.float32)
    for y in prange(h):
        for x in range(w):
            inv=ONE/F(max(1,counts[y,x]))
            for k in range(3):
                out[y,x,k]=srgb_scalar(output[y,x,k]*inv)
    return out


def render_pass(width,height,*args):
    output=np.zeros((height,width,3),np.float32)
    render_accumulate(output,width,height,*args)
    return output


@njit(cache=True, inline="always", fastmath=True)
def srgb_scalar(value):
    v=max(ZERO,value)
    mapped=v/(ONE+v)
    return min(ONE,F(12.92)*mapped if mapped<=F(.0031308) else
                   F(1.055)*mapped**F(1/2.4)-F(.055))


@njit(cache=True, parallel=True, nogil=True, fastmath=True)
def display_float(accumulation,samples):
    h,w=accumulation.shape[:2]
    out=np.empty((h,w,3),np.float32)
    inv=ONE/F(max(1,samples))
    for y in prange(h):
        for x in range(w):
            for k in range(3):
                out[y,x,k]=srgb_scalar(accumulation[y,x,k]*inv)
    return out


@njit(cache=True, parallel=True, nogil=True, fastmath=True)
def float_to_rgb(display):
    h,w=display.shape[:2]
    out=np.empty((h,w,3),np.uint8)
    for y in prange(h):
        for x in range(w):
            for k in range(3):
                out[y,x,k]=np.uint8(min(F(255),max(ZERO,display[y,x,k]*F(255)+HALF)))
    return out


def to_rgb(accumulation,samples):
    return float_to_rgb(display_float(accumulation,samples))


# ------------------------ Neural adaptive denoiser -----------------------
@njit(cache=True, parallel=True, nogil=True, fastmath=True)
def guide_pass(width,height,eye,forward,right,up,fov,types,positions,
               sizes,rotations,colors,roughness,emission,light_indices,
               cornell,bounds,nodes,order,planes,cs,depth):
    guide=np.empty((height,width,6),np.float32)
    scale=math.tan(F(fov)*F(math.pi/360))
    sx=TWO/F(width)*scale*F(width)/F(height)
    sy=TWO/F(height)*scale
    half_aspect=scale*F(width)/F(height)
    for y in prange(height):
        for x in range(width):
            u=(F(x)+HALF)*sx-half_aspect
            v=scale-(F(y)+HALF)*sy
            dx,dy,dz=norm3(forward[0]+u*right[0]+v*up[0],
                           forward[1]+u*right[1]+v*up[1],
                           forward[2]+u*right[2]+v*up[2])
            t,idx,nx,ny,nz=intersect_bvh(eye[0],eye[1],eye[2],dx,dy,dz,
                                       types,positions,sizes,bounds,nodes,order,planes,cs)
            guide[y,x,0]=F(idx)
            guide[y,x,1]=nx;guide[y,x,2]=ny;guide[y,x,3]=nz
            guide[y,x,4]=math.log1p(t) if idx>=0 else ZERO
            guide[y,x,5]=roughness[idx] if idx>=0 else ONE
    return guide


# CNN inference and the optional legacy CPU fallback live in neural_denoiser.py.

# ---------------------------- Scene and camera ---------------------------
@dataclass
class Shape:
    name: str
    kind: int
    position: list
    size: float
    color: list
    roughness: float = 1.0
    rotation: float = 0.0  # degrees around vertical Y axis
    emission_enabled: bool = False
    emission_strength: float = 8.0


def initial_shapes():
    # The cube is intentionally placed so multiple planar faces are visible.
    return [
        Shape("Cube", BOX, [-0.88, 0.67, 0.10], 1.34, [0.76, 0.62, 0.32], 0.95, -25.0),
        Shape("Sphere", SPHERE, [0.88, 0.63, -0.35], 1.26, [0.40, 0.69, 0.86], 0.72),
    ]


def scene_arrays(shapes, cornell):
    types, positions, sizes, rotations, colors, roughness, emission = [], [], [], [], [], [], []

    def add(kind, position, half_size, color, diffuse=1.0, power=0.0, rotation=0.0):
        types.append(kind)
        positions.append(position)
        sizes.append(half_size)
        rotations.append(math.radians(rotation))
        colors.append(color)
        roughness.append(diffuse)
        emission.append(power)

    for shape in shapes:
        half = shape.size * 0.5
        add(shape.kind, list(shape.position), [half, half, half],
            list(shape.color), shape.roughness,
            power=shape.emission_strength if shape.emission_enabled else 0.0,
            rotation=shape.rotation)

    # Finite slabs have a solid surface on each face. Cornell box is open in
    # front (+Z), so it is visible from outside and can be entered in fly mode.
    if cornell:
        white = [0.78, 0.78, 0.78]
        add(BOX, [0, -0.06, 0], [2.50, 0.06, 2.60], white)
        add(BOX, [0, 4.06, 0], [2.50, 0.06, 2.60], white)
        add(BOX, [0, 2, -2.55], [2.50, 2.00, 0.06], white)
        add(BOX, [-2.46, 2, 0], [0.06, 2.00, 2.50], [0.75, 0.075, 0.065])
        add(BOX, [2.46, 2, 0], [0.06, 2.00, 2.50], [0.085, 0.66, 0.15])
        light_center = [0.0, 3.895, -0.25]   # bottom of area light
        light_half, light_power = [0.84, 0.73], 12.0
    else:
        add(PLANE, [0, 0, 0], [0, 0, 0], [0.54, 0.54, 0.56])
        light_center = [-1.2, 4.5, 1.15]
        light_half, light_power = [1.25, 1.0], 8.0

    add(BOX, [light_center[0], light_center[1]+0.035, light_center[2]],
        [light_half[0], 0.035, light_half[1]], [1, 1, 1], 1.0, light_power)
    ts=np.asarray(types,np.int32)
    ps=np.asarray(positions,np.float32)
    ss=np.asarray(sizes,np.float32)
    rs=np.asarray(rotations,np.float32)
    em=np.asarray(emission,np.float32)
    return (ts,ps,ss,rs,np.asarray(colors,np.float32),np.asarray(roughness,np.float32),
            em,np.flatnonzero(em>0).astype(np.int32),bool(cornell),
            *build_bvh(ts,ps,ss,rs))



@dataclass
class Camera:
    position: np.ndarray = field(default_factory=lambda: np.array([3.4, 2.6, 6.1], np.float32))
    yaw: float = math.radians(-29.0)
    pitch: float = math.radians(-12.0)
    fov: float = F(48.0)

    def reset(self, cornell=False):
        if cornell:
            self.position = np.array([0.0, 2.05, 7.35], np.float32)
            self.yaw, self.pitch = 0.0, math.radians(-4.1)
        else:
            self.position = np.array([3.4, 2.6, 6.1], np.float32)
            self.yaw, self.pitch = math.radians(-29.0), math.radians(-12.0)
        self.fov = F(48.0)

    def basis(self):
        sy, cy = math.sin(self.yaw), math.cos(self.yaw)
        sp, cp = math.sin(self.pitch), math.cos(self.pitch)
        forward = np.array([sy*cp, sp, -cy*cp], np.float32)
        right = np.array([cy, 0.0, sy], np.float32)
        up = np.array([-sy*sp, cp, cy*sp], np.float32)
        return forward, right, up

    def move(self, forward, right, vertical, sprint, dt):
        # Movement is level relative to yaw, independent of looking up/down.
        sy, cy = math.sin(self.yaw), math.cos(self.yaw)
        direction = np.array([forward*sy + right*cy, vertical,
                              -forward*cy + right*sy], dtype=np.float32)
        length = math.sqrt(float(direction[0]*direction[0]+direction[1]*direction[1]+direction[2]*direction[2]))
        if length == 0.0:
            return False
        speed = 2.5 * (3.0 if sprint else 1.0)
        self.position += direction / length * speed * dt
        return True

    def look(self, dx, dy):
        self.yaw = (self.yaw + dx*0.003 + math.pi) % (2*math.pi) - math.pi
        limit = math.radians(89.0)
        self.pitch = max(-limit, min(limit, self.pitch - dy*0.003))


# ------------------------- Progressive render worker --------------------
class RenderWorker(QThread):
    # Backend text is actual runtime state, never a hardcoded GPU claim.
    frame_ready = Signal(object, int, int, float, str, str, int)
    stats_ready = Signal(object)
    render_error = Signal(str)
    denoise_error = Signal(str, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.condition = threading.Condition()
        self.pending = None
        self.stopping = False
        self.denoise_enabled = False
        self.denoise_dirty = False
        self.denoise_epoch = 0
        self.paused = False
        self.busy = False
        self._async = AsyncDenoiser(self._denoised_frame, self._denoise_failed)

    def submit(self, request):
        with self.condition:
            self.pending = request   # latest camera/scene always wins
            # Abandon queued obsolete frames. In-flight work is harmless;
            # revisions and epochs protect the viewport from stale results.
            self._async.cancel_pending()
            self.condition.notify()

    def set_denoise(self, enabled):
        with self.condition:
            self.denoise_enabled = bool(enabled)
            self.denoise_dirty = True
            self.denoise_epoch += 1
            self._async.cancel_pending()
            self.condition.notify()

    def _denoised_frame(self, rgb, revision, samples, ms, backend, detail, epoch):
        # Called on the independent Python inference thread. Qt delivers the
        # signal to its main GUI thread. The CPU render loop never waits here.
        with self.condition:
            if self.stopping or not self.denoise_enabled or epoch != self.denoise_epoch:
                return
            self.frame_ready.emit(rgb,revision,samples,ms,backend,detail,epoch)

    def _denoise_failed(self,message,epoch):
        with self.condition:
            if self.stopping or epoch != self.denoise_epoch:
                return
            self.denoise_enabled=False
            self.denoise_dirty=True
            self.denoise_epoch+=1
            self._async.cancel_pending()
            self.denoise_error.emit(message,self.denoise_epoch)
            self.condition.notify()

    def stop(self):
        with self.condition:
            self.stopping = True
            self.condition.notify_all()
        self._async.stop()

    def set_paused(self,value):
        with self.condition:
            self.paused=bool(value)
            if value:self._async.cancel_pending()
            self.condition.notify_all()

    def is_idle(self):
        with self.condition:
            return not self.busy and self._async.idle()

    def run(self):
        active=None;buffers=None;guides=None;passes=0;finished=False
        total_primary=total_path=total_shadow=0;total_ms=0.0;remaining=0
        try:
            while True:
                with self.condition:
                    self.busy=False
                    while (not self.stopping and (self.paused or
                           (self.pending is None and (active is None or finished)
                            and not (buffers is not None and self.denoise_dirty)))):
                        self.condition.wait()
                    if self.stopping:return
                    if self.pending is not None:
                        active,self.pending=self.pending,None
                        buffers=guides=None;passes=0;finished=False
                        total_primary=total_path=total_shadow=0;total_ms=0.0
                    enabled=self.denoise_enabled;dirty=self.denoise_dirty
                    epoch=self.denoise_epoch;self.denoise_dirty=False
                    self.busy=True
                t0=time.perf_counter()
                adaptive=active.get("adaptive",False)
                target=active["target"]
                width,height=active["args"][:2]
                if buffers is None:
                    buffers=sampling_buffers(width,height);remaining=width*height
                output,counts,mean,m2,mask=buffers
                pass_ms=0.0;primary=path=shadow=0
                if passes==0 or (not finished and not dirty):
                    st=time.perf_counter()
                    primary,path,shadow,remaining=adaptive_pass(*buffers,adaptive,
                        min(target,active.get("min_spp",8)),F(active.get("relative",.08)),
                        F(active.get("absolute",.015)),active.get("seed",4050),passes,*active["args"])
                    pass_ms=(time.perf_counter()-st)*1000
                    total_primary+=primary;total_path+=path;total_shadow+=shadow;total_ms+=pass_ms
                    passes+=1
                    finished=passes>=target or (adaptive and remaining==0)
                if not dirty and not finished and passes>2 and passes%(4 if enabled else 2)!=0:
                    continue
                display=display_adaptive(output,counts)
                revision=active["revision"]
                snapshot=counts.copy()
                stats=dict(revision=revision,passes=passes,target=target,adaptive=adaptive,
                    width=width,height=height,counts=snapshot,avg_spp=total_primary/(width*height),
                    min_spp=int(snapshot.min()),max_spp=int(snapshot.max()),primary_samples=total_primary,
                    path_rays=total_path,shadow_rays=total_shadow,pass_ms=pass_ms,render_ms=total_ms,
                    pass_rays=path+shadow,rays_per_sec=(total_path+total_shadow)*1000/max(.001,total_ms),
                    converged=1-remaining/(width*height) if adaptive else 0.0,finished=finished,
                    saved_fraction=1-total_primary/(width*height*target) if finished else None,
                    preview=active.get("preview",False),dropped=self._async.dropped)
                self.stats_ready.emit(stats)
                if enabled:
                    if passes==1 or dirty:
                        self.frame_ready.emit(float_to_rgb(display),revision,passes,
                            (time.perf_counter()-t0)*1000,"CNN pending",
                            "CPU rendering continues during asynchronous inference.",epoch)
                    try:
                        if guides is None:guides=guide_pass(*active["args"])
                        with self.condition:
                            if (self.denoise_enabled and epoch==self.denoise_epoch and not self.paused
                                and not self.stopping and (self.pending is None or self.pending["revision"]<=revision)):
                                self._async.submit(display,guides,passes,revision,epoch,snapshot if adaptive else None)
                    except Exception as exc:self._denoise_failed(f"{type(exc).__name__}: {exc}",epoch)
                else:
                    self.frame_ready.emit(float_to_rgb(display),revision,passes,
                        (time.perf_counter()-t0)*1000,"Raw","",epoch)
        except Exception as exc:self.render_error.emit(f"{type(exc).__name__}: {exc}")
        finally:
            with self.condition:self.busy=False
            self._async.close()


# ----------------------------- Windows theme -----------------------------
OLED_STYLE = """
QWidget { background-color: #000000; color: #ffffff; font-size: 13px; }
QMainWindow, QScrollArea, QScrollArea > QWidget > QWidget { background: #000000; }
QLabel { background: #000000; color: #ffffff; }
QGroupBox { border: 1px solid #303030; border-radius: 5px; margin-top: 15px;
            padding: 12px 7px 7px 7px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px;
                   background: #000000; color: #ffffff; }
QPushButton, QComboBox, QDoubleSpinBox, QSpinBox {
    background: #000000; color: #ffffff; border: 1px solid #555555;
    border-radius: 4px; padding: 6px 8px; min-height: 20px;
}
QPushButton:hover, QComboBox:hover, QDoubleSpinBox:hover, QSpinBox:hover {
    border-color: #ffffff; background: #000000;
}
QPushButton:pressed { border-color: #ffffff; color: #ffffff; background: #000000; }
QPushButton:disabled, QComboBox:disabled, QDoubleSpinBox:disabled {
    color: #777777; border-color: #262626;
}
QListWidget, QAbstractItemView, QLineEdit {
    background: #000000; color: #ffffff; border: 1px solid #333333;
    selection-background-color: #242424; selection-color: #ffffff;
}
QListWidget::item { padding: 6px; }
QListWidget::item:selected { background: #202020; border: 1px solid #777777; }
QCheckBox { background: #000000; color: #ffffff; spacing: 8px; }
QCheckBox::indicator { width: 17px; height: 17px; }
QComboBox QAbstractItemView { background: #000000; color: #ffffff; }
QSlider::groove:horizontal { background: #353535; height: 4px; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #eeeeee; height: 4px; border-radius: 2px; }
QSlider::handle:horizontal { background: #ffffff; width: 13px; height: 13px;
                            margin: -5px 0; border-radius: 6px; }
QSlider::handle:horizontal:disabled { background: #555555; }
QToolTip { background: #000000; color: #ffffff; border: 1px solid #555555; }
QScrollBar:vertical { background: #000000; width: 10px; margin: 0; }
QScrollBar::handle:vertical { background: #555555; min-height: 20px; border-radius: 4px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: #000000; }
"""


def apply_oled_theme(app):
    app.setStyle("Fusion")
    palette = QPalette()
    for role in (
        QPalette.ColorRole.Window, QPalette.ColorRole.Base,
        QPalette.ColorRole.AlternateBase, QPalette.ColorRole.Button,
        QPalette.ColorRole.ToolTipBase,
    ):
        palette.setColor(role, QColor("#000000"))
    for role in (
        QPalette.ColorRole.WindowText, QPalette.ColorRole.Text,
        QPalette.ColorRole.ButtonText, QPalette.ColorRole.ToolTipText,
        QPalette.ColorRole.BrightText, QPalette.ColorRole.HighlightedText,
    ):
        palette.setColor(role, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#282828"))
    palette.setColor(QPalette.ColorRole.Mid, QColor("#444444"))
    palette.setColor(QPalette.ColorRole.Dark, QColor("#222222"))
    palette.setColor(QPalette.ColorRole.Light, QColor("#ffffff"))
    app.setPalette(palette)
    app.setStyleSheet(OLED_STYLE)


def apply_windows_titlebar(window):
    """Use native Windows buttons and black caption where DWM supports it."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes
        set_attr = ctypes.windll.dwmapi.DwmSetWindowAttribute
        set_attr.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p,
                             wintypes.DWORD]
        set_attr.restype = ctypes.c_long
        hwnd = wintypes.HWND(int(window.winId()))

        def set_value(attr, value):
            item = ctypes.c_uint32(value)
            return set_attr(hwnd, attr, ctypes.byref(item), ctypes.sizeof(item))

        # Windows 10/11 immersive-dark caption (older builds use attribute 19).
        if set_value(20, 1) != 0:
            set_value(19, 1)
        # Windows 11 caption/text/border COLORREF. Unsupported on older
        # Windows builds, which keep their native dark theme instead.
        set_value(35, 0x00000000)
        set_value(36, 0x00ffffff)
        set_value(34, 0x00000000)
    except (AttributeError, OSError, TypeError, ValueError):
        # The client-area OLED theme still works if DWM is unavailable.
        pass


# ------------------------------- Viewport --------------------------------
MOVE_KEYS = {
    Qt.Key.Key_W, Qt.Key.Key_A, Qt.Key.Key_S, Qt.Key.Key_D,
    Qt.Key.Key_Shift, Qt.Key.Key_Space, Qt.Key.Key_Control,
}


class Viewport(QWidget):
    camera_look = Signal(float, float)
    capture_changed = Signal(bool)
    resized = Signal()

    def __init__(self):
        super().__init__()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setMinimumSize(320, 200)
        self.keys = set()
        self.captured = False
        self.frame = QPixmap()
        self.overlay_enabled = True
        self.overlay_lines = []
        self.frame_history = []
        self.last_pos = QPoint()
        self.ignore_warp = False
        self.setToolTip("Click to focus. RMB toggles mouse look; Esc releases it.")

    def set_frame(self, rgb):
        h, w, _ = rgb.shape
        image = QImage(rgb.data, w, h, int(rgb.strides[0]),
                       QImage.Format.Format_RGB888).copy()
        self.frame = QPixmap.fromImage(image)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#000000"))
        if not self.frame.isNull():
            scaled = self.frame.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
            rect = QRect((self.width()-scaled.width())//2, (self.height()-scaled.height())//2,
                         scaled.width(), scaled.height())
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawPixmap(rect, self.frame)
        else:
            painter.setPen(QColor("#ffffff"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             "Preparing CPU renderer…")
        if self.overlay_enabled and self.overlay_lines:
            painter.setFont(QFont("Consolas",10))
            panel_width=min(340,self.width()-12)
            line_height=17
            panel_height=14+line_height*len(self.overlay_lines)+39
            painter.fillRect(QRect(6,6,panel_width,panel_height),QColor(0,0,0,225))
            for i,line in enumerate(self.overlay_lines):
                painter.setPen(QColor("#8df4a0" if i==0 else "#ffffff"))
                painter.drawText(14,23+i*line_height,line)
            y0=6+panel_height-28
            painter.setPen(QColor("#444444"))
            painter.drawLine(14,y0+22,panel_width-4,y0+22)
            hist=self.frame_history[-60:]
            if len(hist)>1:
                hi=max(35.,max(hist))
                painter.setPen(QColor("#76e895"))
                for j in range(1,len(hist)):
                    x0=14+int((j-1)*(panel_width-18)/max(1,len(hist)-1))
                    x1=14+int(j*(panel_width-18)/max(1,len(hist)-1))
                    painter.drawLine(x0,y0+22-int(22*hist[j-1]/hi),x1,y0+22-int(22*hist[j]/hi))
        painter.end()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.resized.emit()

    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.release_capture()
            event.accept()
        elif key in MOVE_KEYS:
            self.keys.add(key)
            event.accept()
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() in MOVE_KEYS:
            if not event.isAutoRepeat():
                self.keys.discard(event.key())
            event.accept()
        else:
            super().keyReleaseEvent(event)

    def focusOutEvent(self, event):
        self.release_capture()
        super().focusOutEvent(event)

    def mousePressEvent(self, event):
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        if event.button() == Qt.MouseButton.RightButton:
            if self.captured:
                self.release_capture()
            else:
                self.captured = True
                self.last_pos = event.globalPosition().toPoint()
                self.setCursor(Qt.CursorShape.BlankCursor)
                self.grabMouse()
                self.capture_changed.emit(True)
                self.recenter()
            event.accept()
        else:
            super().mousePressEvent(event)

    def recenter(self):
        # QCursor warping is supported on Windows and X11, but not all
        # Wayland compositors. Wayland continues with relative local deltas.
        if QApplication.platformName().lower().startswith("wayland"):
            return
        center = self.mapToGlobal(self.rect().center())
        # Remember the current anchor before warping. Ignore only the synthetic
        # move to this exact coordinate, not real movement after the warp.
        self.last_pos = center
        self.ignore_warp = True
        QCursor.setPos(center)

    def mouseMoveEvent(self, event):
        if not self.captured:
            super().mouseMoveEvent(event)
            return
        pos = event.globalPosition().toPoint()
        if self.ignore_warp and pos == self.last_pos:
            self.ignore_warp = False
            event.accept()
            return
        delta = pos - self.last_pos
        self.last_pos = pos
        self.ignore_warp = False
        if delta.x() or delta.y():
            self.camera_look.emit(float(delta.x()), float(delta.y()))
            self.recenter()
        event.accept()

    def release_capture(self):
        self.keys.clear()
        if self.captured:
            self.captured = False
            self.ignore_warp = False
            self.releaseMouse()
            self.unsetCursor()
            self.capture_changed.emit(False)


# ----------------------------- Main window -------------------------------
class RayLab(QMainWindow):
    def __init__(self, start_renderer=True):
        super().__init__()
        self.setWindowTitle("RayLab V5 · CPU Ray Tracing")
        self.resize(1280, 820)
        self.camera = Camera()
        self.shapes = initial_shapes()
        self.scene_cache = None
        self.cornell = False
        self.revision = 0
        self.minimum_frame_revision = 0
        self.displayed_revision = -1
        self.moving = False
        self.last_input = 0.0
        self.last_submit = 0.0
        self.last_tick = time.perf_counter()
        self.updating_editor = False
        self._applying_preset=False
        self.monitor=PerformanceMonitor()
        self.drs=DynamicResolution()
        self.latest_stats=None
        self.latest_rgb=None
        self.latest_rgb_revision=-1
        self.latest_cnn_ms=None
        self.latest_cnn_time=0.0
        self.benchmark_running=False
        self.benchmark_process=None
        self.worker = RenderWorker(self)
        self.worker.frame_ready.connect(self.on_frame)
        self.worker.stats_ready.connect(self.on_stats)
        self.worker.render_error.connect(self.on_error)
        self.worker.denoise_error.connect(self.on_denoise_error)
        self.worker_started = start_renderer

        root = QWidget()
        self.setCentralWidget(root)
        layout = QHBoxLayout(root)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(12)

        left = QVBoxLayout()
        self.title = QLabel("RayLab V5")
        self.title.setStyleSheet("font-size: 20px; font-weight: 600;")
        left.addWidget(self.title)
        self.viewport = Viewport()
        left.addWidget(self.viewport, 1)
        self.status = QLabel("Initializing CPU renderer (first run compiles kernels)…")
        self.status.setWordWrap(True)
        left.addWidget(self.status)
        controls = QLabel("WASD Move  •  Shift Sprint  •  RMB Mouse look  •  F1 Stats  •  F3 Heatmap  •  F4 CNN  •  F5 Benchmark")
        controls.setWordWrap(True)
        left.addWidget(controls)
        layout.addLayout(left, 1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setMinimumWidth(315)
        scroll.setMaximumWidth(365)
        sidebar = QWidget()
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(4, 0, 5, 0)
        side.setSpacing(8)
        scroll.setWidget(sidebar)
        layout.addWidget(scroll)

        scene_box = QGroupBox("Scene and display")
        scene_layout = QVBoxLayout(scene_box)
        self.cornell_toggle = QCheckBox("Cornell box view")
        self.cornell_toggle.setToolTip("Open-front room with red/green walls and a ceiling area light.")
        self.cornell_toggle.toggled.connect(self.toggle_cornell)
        scene_layout.addWidget(self.cornell_toggle)
        self.denoise_toggle = QCheckBox("Neural denoising")
        self.denoise_toggle.setToolTip("Geometry-aware CNN, CUDA FP16 preferred via ONNX Runtime. "
                                       "Inference runs asynchronously; ray samples are preserved.")
        self.denoise_toggle.toggled.connect(self.denoise_changed)
        scene_layout.addWidget(self.denoise_toggle)
        self.backend_label = QLabel("Off · raw render")
        self.backend_label.setWordWrap(True)
        self.backend_label.setStyleSheet("color: #bbbbbb; font-size: 11px;")
        scene_layout.addWidget(self.backend_label)
        self.overlay_toggle=QCheckBox("Performance overlay (F1)")
        self.overlay_toggle.setChecked(True)
        self.overlay_toggle.toggled.connect(self.overlay_changed)
        scene_layout.addWidget(self.overlay_toggle)
        self.heatmap_toggle=QCheckBox("Sample density heatmap (F3)")
        self.heatmap_toggle.toggled.connect(self.heatmap_changed)
        scene_layout.addWidget(self.heatmap_toggle)
        self.heatmap_label=QLabel("")
        self.heatmap_label.setWordWrap(True)
        self.heatmap_label.setVisible(False)
        scene_layout.addWidget(self.heatmap_label)
        reset = QPushButton("Reset camera")
        reset.clicked.connect(self.reset_camera)
        scene_layout.addWidget(reset)
        side.addWidget(scene_box)

        objects_box = QGroupBox("Objects")
        objects_layout = QVBoxLayout(objects_box)
        self.object_list = QListWidget()
        self.object_list.setMinimumHeight(78)
        self.object_list.setMaximumHeight(122)
        self.object_list.currentRowChanged.connect(self.load_editor)
        objects_layout.addWidget(self.object_list)
        add_row = QHBoxLayout()
        add_cube, add_sphere = QPushButton("+ Cube"), QPushButton("+ Sphere")
        add_cube.clicked.connect(lambda: self.add_shape(BOX))
        add_sphere.clicked.connect(lambda: self.add_shape(SPHERE))
        add_row.addWidget(add_cube)
        add_row.addWidget(add_sphere)
        objects_layout.addLayout(add_row)
        self.remove_button = QPushButton("Remove selected")
        self.remove_button.clicked.connect(self.remove_shape)
        objects_layout.addWidget(self.remove_button)
        side.addWidget(objects_box)

        self.editor = QGroupBox("Selected object")
        form = QFormLayout(self.editor)
        self.xyz = []
        for axis in "XYZ":
            spin = QDoubleSpinBox()
            spin.setRange(-30.0, 30.0)
            spin.setDecimals(2)
            spin.setSingleStep(0.1)
            spin.valueChanged.connect(self.edit_shape)
            self.xyz.append(spin)
            form.addRow(axis, spin)
        self.size_spin = QDoubleSpinBox()
        self.size_spin.setRange(0.10, 10.0)
        self.size_spin.setSingleStep(0.1)
        self.size_spin.setDecimals(2)
        self.size_spin.valueChanged.connect(self.edit_shape)
        form.addRow("Size / diameter", self.size_spin)
        self.rotation_spin = QDoubleSpinBox()
        self.rotation_spin.setRange(-180.0, 180.0)
        self.rotation_spin.setDecimals(1)
        self.rotation_spin.setSingleStep(5.0)
        self.rotation_spin.setSuffix("°")
        self.rotation_spin.valueChanged.connect(self.edit_shape)
        form.addRow("Cube rotation", self.rotation_spin)
        self.rough_slider = QSlider(Qt.Orientation.Horizontal)
        self.rough_slider.setRange(0, 100)
        self.rough_slider.setSingleStep(1)
        self.rough_slider.setPageStep(10)
        self.rough_slider.setToolTip("Drag from 0 (mirror) to 1 (matte)")
        self.rough_spin = QDoubleSpinBox()
        self.rough_spin.setRange(0.0, 1.0)
        self.rough_spin.setSingleStep(0.01)
        self.rough_spin.setDecimals(2)
        self.rough_spin.setMaximumWidth(78)
        self.rough_slider.valueChanged.connect(lambda v: self.rough_spin.setValue(v/100.0))
        self.rough_spin.valueChanged.connect(self.roughness_changed)
        rough_row = QHBoxLayout()
        rough_row.setSpacing(8)
        rough_row.addWidget(self.rough_slider, 1)
        rough_row.addWidget(self.rough_spin)
        form.addRow("Roughness", rough_row)
        self.rough_spin.setToolTip("0 = sharp mirror, 1 = fully matte, intermediate = glossy")
        self.color_button = QPushButton("Choose color")
        self.color_button.clicked.connect(self.choose_color)
        form.addRow("Shape color", self.color_button)
        self.emission_toggle = QCheckBox("Emit light")
        self.emission_toggle.setToolTip("Make this object a colored light source, illuminating other surfaces.")
        self.emission_toggle.toggled.connect(self.edit_shape)
        form.addRow("Emission", self.emission_toggle)
        self.emission_spin = QDoubleSpinBox()
        self.emission_spin.setRange(0.1, 100.0)
        self.emission_spin.setDecimals(1)
        self.emission_spin.setSingleStep(1.0)
        self.emission_spin.valueChanged.connect(self.edit_shape)
        self.emission_spin.setToolTip("Emitted radiance multiplier; the shape color determines emitted color.")
        form.addRow("Light strength", self.emission_spin)
        side.addWidget(self.editor)

        render_box = QGroupBox("CPU rendering")
        render_form = QFormLayout(render_box)
        self.preset=QComboBox()
        self.preset.addItems(["Custom",*PRESETS.keys()])
        render_form.addRow("Preset",self.preset)
        self.quality = QComboBox()
        self.quality.addItems(["Fast (240 px)", "Balanced (384 px)", "High (640 px)", "Ultra (960 px)"])
        self.quality.setCurrentIndex(1)
        self.quality.currentIndexChanged.connect(self.render_settings_changed)
        render_form.addRow("Resolution", self.quality)
        self.samples = QSpinBox()
        self.samples.setRange(1, 512)
        self.samples.setValue(32)
        self.samples.valueChanged.connect(self.render_settings_changed)
        render_form.addRow("Maximum SPP", self.samples)
        self.depth = QSpinBox()
        self.depth.setRange(1, 12)
        self.depth.setValue(4)
        self.depth.valueChanged.connect(self.render_settings_changed)
        render_form.addRow("Ray bounces", self.depth)
        self.adaptive_toggle=QCheckBox("Variance-based sampling")
        self.adaptive_toggle.setChecked(True)
        self.adaptive_toggle.toggled.connect(self.render_settings_changed)
        render_form.addRow(self.adaptive_toggle)
        self.min_spp=QSpinBox();self.min_spp.setRange(2,64);self.min_spp.setValue(8)
        self.min_spp.valueChanged.connect(self.render_settings_changed)
        render_form.addRow("Minimum SPP",self.min_spp)
        self.relative_error=QDoubleSpinBox();self.relative_error.setRange(.01,.50)
        self.relative_error.setDecimals(2);self.relative_error.setSingleStep(.01);self.relative_error.setValue(.08)
        self.relative_error.valueChanged.connect(self.render_settings_changed)
        render_form.addRow("Relative error",self.relative_error)
        self.absolute_error=QDoubleSpinBox();self.absolute_error.setRange(.001,.2)
        self.absolute_error.setDecimals(3);self.absolute_error.setSingleStep(.005);self.absolute_error.setValue(.015)
        self.absolute_error.valueChanged.connect(self.render_settings_changed)
        render_form.addRow("Absolute error",self.absolute_error)
        self.dynamic_toggle=QCheckBox("Dynamic moving resolution")
        self.dynamic_toggle.setChecked(True)
        self.dynamic_toggle.toggled.connect(self.render_settings_changed)
        render_form.addRow(self.dynamic_toggle)
        self.target_fps=QComboBox();self.target_fps.addItems(["30","60","120"])
        self.target_fps.currentIndexChanged.connect(self.render_settings_changed)
        render_form.addRow("Target FPS",self.target_fps)
        self.preset.currentTextChanged.connect(self.apply_preset)
        side.addWidget(render_box)
        research=QGroupBox("Research benchmark")
        research_layout=QVBoxLayout(research)
        self.benchmark_button=QPushButton("Run benchmark → CSV (F5)")
        self.benchmark_button.clicked.connect(self.run_benchmark)
        research_layout.addWidget(self.benchmark_button)
        self.benchmark_label=QLabel("Fixed scenes · seeded sampling · PSNR / SSIM")
        self.benchmark_label.setWordWrap(True);research_layout.addWidget(self.benchmark_label)
        side.addWidget(research)
        side.addStretch(1)

        self.viewport.camera_look.connect(self.look_camera)
        self.viewport.capture_changed.connect(self.capture_changed)
        self.viewport.resized.connect(self.resize_preview)
        self.resize_timer = QTimer(self)
        self.resize_timer.setSingleShot(True)
        self.resize_timer.timeout.connect(self.invalidate_scene)
        self.populate_objects(0)

        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        if self.worker_started:
            self.worker.start()
            self.timer.start(16)
            QTimer.singleShot(50, self.invalidate_scene)
        self.perf_timer=QTimer(self);self.perf_timer.timeout.connect(self.refresh_overlay)
        self.perf_timer.start(500)
        self.shortcuts=[]
        for key,fn in [("F1",self.overlay_toggle.click),("F3",self.heatmap_toggle.click),
                       ("F4",self.denoise_toggle.click),("F5",self.run_benchmark)]:
            shortcut=QShortcut(QKeySequence(key),self);shortcut.activated.connect(fn);self.shortcuts.append(shortcut)
        QTimer.singleShot(0, self.viewport.setFocus)

    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, lambda: apply_windows_titlebar(self))

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange:
            if not self.isActiveWindow() and hasattr(self, "viewport"):
                self.viewport.release_capture()

    def resize_preview(self):
        if hasattr(self, "resize_timer") and not self.benchmark_running:
            self.resize_timer.start(150)

    def populate_objects(self, selected=0):
        self.object_list.blockSignals(True)
        self.object_list.clear()
        for index, shape in enumerate(self.shapes):
            self.object_list.addItem(f"{index+1}. {shape.name}")
        row = min(max(selected, 0), len(self.shapes)-1)
        self.object_list.setCurrentRow(row)
        self.object_list.blockSignals(False)
        self.load_editor(row)

    def load_editor(self, row):
        valid = 0 <= row < len(self.shapes)
        self.editor.setEnabled(valid)
        self.remove_button.setEnabled(valid)
        if not valid:
            return
        self.updating_editor = True
        shape = self.shapes[row]
        for i in range(3):
            self.xyz[i].setValue(shape.position[i])
        self.size_spin.setValue(shape.size)
        self.rotation_spin.setEnabled(shape.kind == BOX)
        self.rotation_spin.setValue(shape.rotation)
        self.rough_spin.setValue(shape.roughness)
        self.rough_slider.setValue(round(shape.roughness*100))
        self.emission_toggle.setChecked(shape.emission_enabled)
        self.emission_spin.setValue(shape.emission_strength)
        self.emission_spin.setEnabled(shape.emission_enabled)
        swatch = QPixmap(18, 18)
        swatch.fill(QColor.fromRgbF(*shape.color))
        self.color_button.setIcon(QIcon(swatch))
        self.color_button.setText("Color  #" + "".join(f"{round(c*255):02X}" for c in shape.color))
        self.updating_editor = False

    def roughness_changed(self, value):
        self.rough_slider.blockSignals(True)
        self.rough_slider.setValue(round(value*100))
        self.rough_slider.blockSignals(False)
        self.edit_shape()

    def edit_shape(self, *args):
        if self.updating_editor:
            return
        row = self.object_list.currentRow()
        if 0 <= row < len(self.shapes):
            shape = self.shapes[row]
            shape.position = [spin.value() for spin in self.xyz]
            shape.size = self.size_spin.value()
            shape.rotation = self.rotation_spin.value()
            shape.roughness = self.rough_spin.value()
            shape.emission_enabled = self.emission_toggle.isChecked()
            shape.emission_strength = self.emission_spin.value()
            self.emission_spin.setEnabled(shape.emission_enabled)
            self.invalidate_scene()

    def add_shape(self, kind):
        # Place added objects at distinct starting locations on the floor.
        candidates = [[0.0, 0.45, 1.25], [-1.55, 0.45, -1.50],
                      [1.55, 0.45, -1.50], [0.0, 0.45, -1.72]]
        position = candidates[(len(self.shapes)-2) % len(candidates)]
        self.shapes.append(Shape("Cube" if kind == BOX else "Sphere", kind,
                                 list(position), 0.9, [0.72, 0.72, 0.72], rotation=-25.0 if kind == BOX else 0.0))
        self.populate_objects(len(self.shapes)-1)
        self.invalidate_scene()
        self.viewport.setFocus()

    def remove_shape(self):
        row = self.object_list.currentRow()
        if 0 <= row < len(self.shapes):
            self.shapes.pop(row)
            self.populate_objects(row)
            self.invalidate_scene()
        self.viewport.setFocus()

    def choose_color(self):
        row = self.object_list.currentRow()
        if not (0 <= row < len(self.shapes)):
            return
        shape = self.shapes[row]
        initial = QColor.fromRgbF(*shape.color)
        dialog = QColorDialog(initial, self)
        dialog.setWindowTitle("Object color")
        dialog.setOption(QColorDialog.ColorDialogOption.DontUseNativeDialog, True)
        QTimer.singleShot(0, lambda: apply_windows_titlebar(dialog))
        if dialog.exec() == QColorDialog.DialogCode.Accepted:
            color = dialog.selectedColor()
            shape.color = [color.redF(), color.greenF(), color.blueF()]
            self.load_editor(row)
            self.invalidate_scene()

    def toggle_cornell(self, checked):
        self.cornell = bool(checked)
        self.reset_camera()

    def reset_camera(self):
        self.viewport.release_capture()
        self.camera.reset(self.cornell)
        self.moving = False
        self.invalidate_scene()
        self.viewport.setFocus()

    def render_settings_changed(self, *args):
        if self._applying_preset:return
        if hasattr(self,"preset"):
            self.preset.blockSignals(True);self.preset.setCurrentIndex(0);self.preset.blockSignals(False)
        self.invalidate_scene()

    def apply_preset(self,name):
        if name not in PRESETS:return
        self._applying_preset=True
        q,spp,bounces,adaptive,dynamic,fps=PRESETS[name]
        self.quality.setCurrentIndex(q);self.samples.setValue(spp);self.depth.setValue(bounces)
        self.adaptive_toggle.setChecked(adaptive);self.dynamic_toggle.setChecked(dynamic)
        self.target_fps.setCurrentText(str(fps));self.denoise_toggle.setChecked(True)
        self._applying_preset=False
        self.drs.reset([240,384,640,960][q])
        self.invalidate_scene()

    def overlay_changed(self,enabled):
        self.viewport.overlay_enabled=enabled
        self.viewport.update()

    def heatmap_changed(self,enabled):
        self.heatmap_label.setVisible(enabled)
        if enabled and self.latest_stats is not None:
            st=self.latest_stats
            self.viewport.set_frame(density_heatmap(st["counts"],st["target"]))
        elif not enabled and self.latest_rgb is not None:
            self.viewport.set_frame(self.latest_rgb)
        self.viewport.update()

    def on_stats(self,st):
        if st["revision"]<self.minimum_frame_revision or (self.latest_stats and st["revision"]<self.latest_stats["revision"]):
            return
        self.latest_stats=st
        if st["preview"] and self.dynamic_toggle.isChecked():
            cap=[240,384,640,960][self.quality.currentIndex()]
            gpu=self.latest_cnn_ms if self.denoise_toggle.isChecked() and time.perf_counter()-self.latest_cnn_time<1 else 0
            self.drs.observe(max(st["pass_ms"],gpu or 0),int(self.target_fps.currentText()),cap)
        if self.heatmap_toggle.isChecked():
            self.viewport.set_frame(density_heatmap(st["counts"],st["target"]))
            self.monitor.frame()
            self.heatmap_label.setText(f"Blue: 0 · Red: {st['target']} spp  |  min {st['min_spp']} / max {st['max_spp']}")
        self.refresh_overlay(poll=False)

    def refresh_overlay(self,poll=True):
        if poll:self.monitor.poll()
        fps,dt,hist=self.monitor.values()
        st=self.latest_stats or {}
        n=lambda v: "—" if v is None else f"{v:.1f}"
        cpu=n(self.monitor.cpu);gpu=n(self.monitor.gpu)
        vram="—" if self.monitor.vram is None else f"{self.monitor.vram[0]/1024:.2f}/{self.monitor.vram[1]/1024:.1f} GB"
        avg=st.get("avg_spp",0);conv=st.get("converged",0)*100
        saved=st.get("saved_fraction")
        saved_str="pending" if saved is None else f"{saved*100:.1f}%"
        self.viewport.overlay_lines=[
            f"{fps:5.1f} image FPS  |  {n(dt)} ms",
            f"CPU pass {n(st.get('pass_ms'))} ms  CNN {n(self.latest_cnn_ms)} ms",
            f"Traversal {st.get('rays_per_sec',0)/1e6:.2f} M rays/s",
            f"SPP avg {avg:.1f} / {st.get('target',0)}   conv {conv:.0f}%",
            f"Primary samples saved: {saved_str}",
            f"CPU {cpu}%   GPU {gpu}%",
            f"RAM {n(self.monitor.rss)} MB  VRAM {vram}",
            f"{st.get('width',0)}×{st.get('height',0)}  {'Adaptive' if st.get('adaptive') else 'Uniform'}",
        ]
        self.viewport.frame_history=hist
        if self.viewport.overlay_enabled:self.viewport.update()

    def run_benchmark(self):
        if self.benchmark_running:return
        path,_=QFileDialog.getSaveFileName(self,"Export reproducible benchmark","raylab_benchmark.csv","CSV (*.csv)")
        if not path:return
        if not path.lower().endswith(".csv"):path+=".csv"
        self.benchmark_running=True
        self.viewport.release_capture();self.timer.stop();self.resize_timer.stop()
        self.worker.set_paused(True)
        self.benchmark_button.setEnabled(False)
        self.benchmark_label.setText("Waiting for renderer to become idle…")
        self._benchmark_path=path
        self._benchmark_wait()

    def _benchmark_wait(self):
        if not self.benchmark_running:return
        if not self.worker.is_idle():
            QTimer.singleShot(100,self._benchmark_wait);return
        proc=QProcess(self);self.benchmark_process=proc
        proc.setProgram(sys.executable)
        proc.setArguments([str(Path(__file__).resolve().with_name("benchmark.py")),"--output",self._benchmark_path,
                           "--width","192","--height","128","--spp","32","--reference-spp","128","--repeats","1"])
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        proc.readyReadStandardOutput.connect(self._benchmark_progress)
        proc.finished.connect(self._benchmark_done)
        proc.errorOccurred.connect(self._benchmark_error)
        self.benchmark_label.setText("Benchmark running (renderer paused)…")
        proc.start()

    def _benchmark_progress(self):
        if self.benchmark_process:
            chunk=bytes(self.benchmark_process.readAllStandardOutput()).decode("utf-8","replace").strip()
            if chunk:self.benchmark_label.setText(chunk.splitlines()[-1][-180:])

    def _benchmark_done(self,code,status):
        if not self.benchmark_running:return
        self.benchmark_label.setText(f"CSV saved: {self._benchmark_path}" if code==0 else f"Benchmark failed (exit {code}). Try benchmark.py in terminal.")
        self._benchmark_resume()

    def _benchmark_error(self,error):
        if self.benchmark_running:
            self.benchmark_label.setText("Benchmark could not start. Run benchmark.py in terminal.")
            self._benchmark_resume()

    def _benchmark_resume(self):
        self.benchmark_running=False;self.benchmark_button.setEnabled(True)
        self.worker.set_paused(False)
        if self.worker_started:self.timer.start(16);self.invalidate_scene()


    def submit_render(self, preview=False, invalidate=False):
        if not self.worker_started or self.benchmark_running:
            return
        self.revision += 1
        if invalidate:
            self.minimum_frame_revision = self.revision
        aspect = max(0.5, min(3.5, self.viewport.width()/max(self.viewport.height(), 1)))
        cap=[240,384,640,960][self.quality.currentIndex()]
        width=(min(cap,self.drs.width) if self.dynamic_toggle.isChecked() else min(160,cap)) if preview else cap
        height = max(64, int(round(width/aspect)))
        if height > 960:
            height = 960
            width = max(64, int(round(height*aspect)))
        forward, right, up = self.camera.basis()
        if self.scene_cache is None:
            self.scene_cache = scene_arrays(self.shapes, self.cornell)
        args = (width, height, self.camera.position.copy(), forward, right, up,
                F(self.camera.fov), *self.scene_cache,
                min(2, self.depth.value()) if preview else self.depth.value())
        self.worker.submit(dict(revision=self.revision, args=args,
                                target=1 if preview else self.samples.value(),preview=preview,
                                adaptive=self.adaptive_toggle.isChecked() and not preview,
                                min_spp=self.min_spp.value(),relative=self.relative_error.value(),
                                absolute=self.absolute_error.value(),seed=4050))
        self.last_submit = time.perf_counter()

    def invalidate_scene(self):
        self.scene_cache = None
        self.submit_render(preview=self.moving, invalidate=True)

    def look_camera(self, dx, dy):
        self.camera.look(dx, dy)
        self.note_movement(time.perf_counter())

    def capture_changed(self, captured):
        if not captured and self.moving:
            self.last_input = time.perf_counter()

    def note_movement(self, now):
        self.last_input = now
        if not self.moving:
            self.moving = True
            self.drs.reset([240,384,640,960][self.quality.currentIndex()])
            self.submit_render(preview=True, invalidate=True)
        elif now - self.last_submit >= (1.0/int(self.target_fps.currentText()) if self.dynamic_toggle.isChecked() else .065):
            self.submit_render(preview=True)

    def tick(self):
        now = time.perf_counter()
        dt = min(0.1, max(0.0, now-self.last_tick))
        self.last_tick = now
        keys = self.viewport.keys
        moved = self.camera.move(
            int(Qt.Key.Key_W in keys) - int(Qt.Key.Key_S in keys),
            int(Qt.Key.Key_D in keys) - int(Qt.Key.Key_A in keys),
            int(Qt.Key.Key_Space in keys) - int(Qt.Key.Key_Control in keys),
            Qt.Key.Key_Shift in keys, dt)
        if moved:
            self.note_movement(now)
        elif self.moving and now - self.last_input > 0.16:
            self.moving = False
            self.submit_render(preview=False, invalidate=True)

    def denoise_changed(self, enabled):
        self.worker.set_denoise(enabled)
        if not enabled:self.latest_cnn_ms=None
        self.backend_label.setText("ONNX Runtime · CUDA preferred" if enabled else "Off · raw render")
        self.backend_label.setToolTip("")

    def on_frame(self, rgb, revision, samples, ms, backend, detail, epoch):
        if epoch != self.worker.denoise_epoch:
            return
        if revision < self.minimum_frame_revision or revision < self.displayed_revision:
            return
        self.displayed_revision = revision
        self.latest_rgb=rgb;self.latest_rgb_revision=revision
        if not self.heatmap_toggle.isChecked():
            self.viewport.set_frame(rgb);self.monitor.frame()
        if backend not in ("Raw","CNN pending"):
            self.latest_cnn_ms=ms;self.latest_cnn_time=time.perf_counter()
        self.refresh_overlay(poll=False)
        mode = "Cornell box" if self.cornell else "Open scene"
        resolution = f"{rgb.shape[1]} × {rgb.shape[0]}"
        st=self.latest_stats
        count = "Moving preview" if self.moving else (
            f"{st['avg_spp']:.1f} avg spp / {st['target']} max" if st and st["revision"]==revision and st["passes"]==samples
            else f"pass {samples}/{self.samples.value()}")
        self.backend_label.setText("Off · raw render" if backend=="Raw" else backend)
        self.backend_label.setToolTip(detail)
        time_label="ms/update" if backend in ("Raw","CNN pending") else "ms/inference"
        self.status.setText(f"{mode}   |   {resolution}   |   {count}   |   {backend}   |   {ms:.1f} {time_label}")

    def on_denoise_error(self, message, epoch):
        if epoch != self.worker.denoise_epoch:
            return
        self.denoise_toggle.blockSignals(True)
        self.denoise_toggle.setChecked(False)
        self.denoise_toggle.blockSignals(False)
        self.backend_label.setText("Denoiser error · raw render")
        self.backend_label.setToolTip(message)
        self.denoise_toggle.setToolTip("Denoiser failed; raw rendering continues. " + message)

    def on_error(self, message):
        self.status.setText("Renderer error: " + message)

    def closeEvent(self, event):
        self.viewport.release_capture()
        self.timer.stop()
        self.resize_timer.stop()
        self.perf_timer.stop();self.monitor.close()
        self.benchmark_running=False
        if self.benchmark_process and self.benchmark_process.state()!=QProcess.ProcessState.NotRunning:
            self.benchmark_process.kill();self.benchmark_process.waitForFinished(2000)
        self.worker.stop()
        if self.worker_started:
            # A running Numba pass cannot be cancelled safely. Wait for that
            # pass (including initial compilation) before destroying QThread.
            self.worker.wait()
        super().closeEvent(event)


# -------------------------- Smoke/regression checks -----------------------
def self_test():
    center = np.zeros(3)
    half = np.ones(3)
    tests = [
        ([0,0,3], [0,0,-1], 2.0, [0,0,1]),
        ([3,0,0], [-1,0,0], 2.0, [1,0,0]),
        ([0,-3,0], [0,1,0], 2.0, [0,-1,0]),
        ([0,0,0], [0,0,1], 1.0, [0,0,1]),
        ([2,0,3], [0,0,-1], INF, [0,0,0]),
    ]
    for origin, direction, expected_t, expected_normal in tests:
        t, n = box_hit(np.array(origin, dtype=float), np.array(direction, dtype=float), center, half)
        assert np.isclose(t, expected_t) and np.allclose(n, expected_normal), (t, n)
    t, n = oriented_box_hit(np.array([0.,0.,3.]), np.array([0.,0.,-1.]), center, half, math.pi/4)
    assert np.isclose(t, 3-math.sqrt(2.0)) and np.isclose(np.linalg.norm(n), 1.0)
    t, n = sphere_hit(np.array([0., 0., 3.]), np.array([0., 0., -1.]), center, 1.0)
    assert np.isclose(t, 2.0) and np.allclose(n, [0,0,1])
    a, b = Camera(), Camera()
    a.move(1,0,0,False,1.0)
    b.move(1,0,0,True,1.0)
    start = Camera().position
    assert np.isclose(np.linalg.norm(b.position-start), 3*np.linalg.norm(a.position-start))
    c = Camera()
    c.move(1,1,0,False,1.0)
    assert np.isclose(np.linalg.norm(c.position-start), 2.5)
    shapes = initial_shapes()
    open_scene, cornell_scene = scene_arrays(shapes, False), scene_arrays(shapes, True)
    assert np.array_equal(open_scene[0][:2], cornell_scene[0][:2])
    assert np.allclose(open_scene[1][:2], cornell_scene[1][:2])
    assert len(cornell_scene[0]) == len(shapes) + 6
    for cornell in [False, True]:
        cam = Camera()
        cam.reset(cornell)
        frame = render_pass(48, 32, cam.position, *cam.basis(), cam.fov,
                            *scene_arrays(shapes, cornell), 3)
        assert frame.shape == (32, 48, 3) and np.isfinite(frame).all()
        assert frame.max() > 0 and frame.min() >= 0
        assert to_rgb(frame, 1).dtype == np.uint8
        print("PASS:", "Cornell box" if cornell else "Open scene", "render")
    assert np.allclose(glossy_direction(np.array([0.,1.,0.]), np.array([0.,1.,0.]), 0.0), [0.,1.,0.])
    shapes[1].emission_enabled = True
    shapes[1].emission_strength = 13.0
    shapes[1].color = [1.0, 0.05, 0.02]
    arrays = scene_arrays(shapes, True)
    assert arrays[6][1] == 13.0 and 1 in arrays[7]
    assert np.allclose(arrays[4][1], [1.0, 0.05, 0.02])
    cam = Camera()
    cam.reset(True)
    args = (48,32,cam.position,*cam.basis(),cam.fov,*arrays,3)
    frame = render_pass(*args)
    guide = guide_pass(*args)
    raw = display_float(frame, 1)
    denoised = cpu_fallback_denoise(raw, guide, 1)
    assert denoised.shape == raw.shape and np.isfinite(denoised).all()
    assert not np.allclose(denoised, raw)
    assert np.min(denoised) >= -1e-6 and np.max(denoised) <= 1.000001
    engine = NeuralDenoiser(prefer_gpu=False)
    cnn = engine.infer(raw,guide,1)
    assert cnn.shape == raw.shape and np.isfinite(cnn).all()
    print("PASS: denoiser backend:",engine.backend)
    shapes[1].emission_enabled = False
    arrays = scene_arrays(shapes, True)
    assert arrays[6][1] == 0.0 and 1 not in arrays[7]
    print("PASS: cube intersections, sphere, movement, sprint, scene preservation")
    # Isolated red sphere over a matte floor: a downward floor ray must receive
    # red direct light only when the sphere emits, even with no ceiling or sky.
    ts = np.array([SPHERE, PLANE], np.int32)
    ps = np.array([[0.,2.,0.],[0.,0.,0.]])
    ss = np.array([[0.6,0.6,0.6],[0.,0.,0.]])
    rs = np.zeros(2)
    cs = np.array([[1.,0.,0.],[1.,1.,1.]])
    rough = np.ones(2)
    origin, down = np.array([1.,1.,0.]), np.array([0.,-1.,0.])
    lit = np.zeros(3)
    dark = np.zeros(3)
    for _ in range(128):
        lit += trace(origin, down, ts, ps, ss, rs, cs, rough,
                     np.array([8.,0.]), np.array([0], np.int32), True, 1)
        dark += trace(origin, down, ts, ps, ss, rs, cs, rough,
                      np.zeros(2), np.empty(0, np.int32), True, 1)
    assert lit[0] > 0 and np.allclose(lit[1:], 0) and np.allclose(dark, 0)
    print("PASS: mirror roughness, colored emission illuminates surfaces, AI denoiser")


def main():
    if "--self-test" in sys.argv:
        self_test()
        return 0
    app = QApplication(sys.argv)
    apply_oled_theme(app)
    window = RayLab()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
