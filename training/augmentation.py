"""Read-consistent affine changes, using a private RNG independent of training RNGs."""
import numpy as np
import torch

def epoch_parameters(read_count,seed,epoch,identity_probability,log_scale_halfwidth,offset_halfwidth):
    rng=np.random.default_rng(np.random.SeedSequence([seed,epoch,1000003]))
    active=rng.random(read_count)>=identity_probability
    a=np.exp(rng.uniform(-log_scale_halfwidth,log_scale_halfwidth,read_count)).astype(np.float32)
    b=rng.uniform(-offset_halfwidth,offset_halfwidth,read_count).astype(np.float32)
    a[~active]=1.;b[~active]=0.
    return a,b,active

def affine(signal,read_indices,scales,offsets):
    return signal*scales[read_indices,None,None]+offsets[read_indices,None,None]

def validate():
    a,b,active=epoch_parameters(10000,2026111010,1,.5,.02,.03)
    assert np.array_equal(a,epoch_parameters(10000,2026111010,1,.5,.02,.03)[0])
    assert .45<float(active.mean())<.55 and np.all(a[~active]==1) and np.all(b[~active]==0)
    assert a.min()>=np.exp(-.02)-1e-7 and a.max()<=np.exp(.02)+1e-7 and abs(b).max()<=.03
    x=torch.arange(24,dtype=torch.float32).reshape(4,1,6);copy=x.clone();rid=torch.tensor([3,3,7,7]);aa=torch.tensor(a);bb=torch.tensor(b)
    y=affine(x,rid,aa,bb);assert torch.equal(x,copy)
    assert torch.allclose(y[1]-y[0],(x[1]-x[0])*aa[3],atol=1e-5)
    assert torch.allclose(y,torch.cat([affine(x[:2],rid[:2],aa,bb),affine(x[2:],rid[2:],aa,bb)]))
    assert torch.equal(affine(x,rid,torch.ones(10000),torch.zeros(10000)),x)
    np.random.seed(17);torch.manual_seed(17);state=np.random.get_state();ts=torch.get_rng_state().clone();epoch_parameters(10000,3,4,.5,.02,.03)
    assert all(np.array_equal(x,y) for x,y in zip(state,np.random.get_state())) and torch.equal(ts,torch.get_rng_state())
    return dict(passed=True,read_consistency=True,identity_exact=True,inputs_not_mutated=True,amplitudes_bounded=True,private_RNG=True,deterministic=True,active_fraction=float(active.mean()))

if __name__=='__main__':
    import json
    print(json.dumps(validate(),indent=2))
