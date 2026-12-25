"""Regression tests for near-contact emissive sphere and cube sampling."""
import numpy as np
from numba import njit
from raylab_cpu_fixed import F, SPHERE, PLANE, BOX, trace_scalar, build_bvh

@njit(cache=True)
def direct_probe(x,types,pos,sizes,colors,rough,em,lights,bounds,nodes,order,planes,cs,n=32768):
    np.random.seed(4050)
    result=np.empty(n,np.float32)
    for k in range(n):
        # Camera ray starts just above the floor, below the sphere.
        result[k]=trace_scalar(F(x),F(.002),F(0),F(0),F(-1),F(0),
          types,pos,sizes,colors,rough,em,lights,True,bounds,nodes,order,planes,cs,1)[0]
    return result

def sample(x,types,pos,sizes,powers):
    t=np.asarray(types,np.int32);p=np.asarray(pos,np.float32);s=np.asarray(sizes,np.float32)
    em=np.asarray(powers,np.float32);lights=np.flatnonzero(em>0).astype(np.int32)
    return direct_probe(x,t,p,s,np.ones((len(t),3),np.float32),
      np.ones(len(t),np.float32),em,lights,*build_bvh(t,p,s,np.zeros(len(t),np.float32)))

def main():
    for x in (.12,.90):
        s=sample(x,[SPHERE,PLANE],[[0,.63,0],[0,0,0]],[[.63,.63,.63],[0,0,0]],[15,0])
        # Expected projected solid angle / pi for a sphere above a diffuse plane.
        # RAY_OFFSET shifts the actual shading point slightly upwards.
        h=.63-.0004;d=np.hypot(x,h)
        expected=15*(.63/d)**2*h/d
        assert np.isfinite(s).all() and s.min()>=0
        assert s.max()<=15.001,(s.max(),x)
        assert abs(s.mean()-expected)<.15,(s.mean(),expected,x)
        print(f'PASS sphere x={x}: mean {s.mean():.3f}, expected {expected:.3f}, max {s.max():.3f}')
    b=sample(.12,[BOX,PLANE],[[0,.505,0],[0,0,0]],[[.5,.5,.5],[0,0,0]],[15,0])
    assert np.isfinite(b).all() and 0<b.mean()<=15 and b.max()<=15.001
    print(f'PASS near-contact emitting box: mean {b.mean():.3f}, max {b.max():.3f}')
    blocked=sample(0,[SPHERE,BOX,PLANE],[[0,.8,0],[0,.3,0],[0,0,0]],
        [[.2,.2,.2],[.5,.05,.5],[0,0,0]],[15,0,0])
    assert np.all(blocked==0)
    print('PASS occluded emitter contributes no direct light')

if __name__=='__main__':
    main()
