"""Dorado v2.1.1 chunking, 9-mer encoding and rough scaling.
Signal normalization uses the bundled nine-base current-level table.
"""
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[1]
BASE=np.full(256,4,np.uint8)
for i,b in enumerate('ACGT'):BASE[ord(b)]=i
LEVELS=None
def get_levels():
    global LEVELS
    if LEVELS is None:LEVELS=np.load(P/'config/refine_kmer_levels.npy')
    return LEVELS

def normalized(seq,raw,info):
    mv=np.asarray(info['mv'],np.int64);ts=info['ts'];ns=info['ns'];stride=int(mv[0]);assert stride==6
    starts=np.repeat(np.arange(len(mv)-1)*stride,mv[1:]);mapping=np.r_[starts,ns-ts]
    assert len(starts)==len(seq) and np.all(np.diff(mapping)>=0)
    # Dorado stores sm/sd in pA, raw ADC scaling is carried out before fp16 conversion.
    dac=raw.signal[ts:ns].astype(np.float32)
    calibration=raw.calibration
    adc_scale=np.float32(info['sd']/calibration.scale)
    adc_shift=np.float32(info['sm']/calibration.scale-calibration.offset)
    signal=((dac-adc_shift)/adc_scale).astype(np.float16).astype(np.float32)
    assert len(signal)==mapping[-1]
    seqcodes=BASE[np.frombuffer(seq.encode(),np.uint8)]
    assert (seqcodes<4).all()
    levels=get_levels();k=int(round(np.log(len(levels))/np.log(4)));assert k==9
    expected=np.zeros(len(seq),np.float32)
    # Match the strict '< size-k' loop of ModBaseScaler.cpp, center_idx=6.
    km=np.lib.stride_tricks.sliding_window_view(seqcodes,k)[:-1]
    idx=km.astype(np.int64)@(4**np.arange(k-1,-1,-1))
    expected[6:6+len(km)]=levels[idx]
    n=min(len(seq),1000);centers=(mapping[:n]+mapping[1:n+1])//2
    obs=signal[np.minimum(centers,len(signal)-1)];exp=expected[:n]
    if len(seq)>20:obs=obs[10:-10];exp=exp[10:-10]
    quants=np.cumsum(np.full(19,.05,np.float32),dtype=np.float32)
    x=np.quantile(obs,quants).astype(np.float32);y=np.quantile(exp,quants).astype(np.float32)
    # C++ accumulation is sequential float32.
    sx=np.cumsum(x,dtype=np.float32)[-1];sy=np.cumsum(y,dtype=np.float32)[-1]
    sx2=np.cumsum(x*x,dtype=np.float32)[-1];sxy=np.cumsum(x*y,dtype=np.float32)[-1]
    denom=np.float32(19)*sx2-sx*sx
    slope=(np.float32(19)*sxy-sx*sy)/denom if denom!=0 else np.float32(1)
    offset=(sy*sx2-sx*sxy)/denom if denom!=0 else np.float32(0)
    # at::Tensor half * scalar and + scalar are separate half operations.
    signal=((signal*slope).astype(np.float16).astype(np.float32)+offset).astype(np.float16).astype(np.float32)
    assert np.isfinite(signal).all() and slope>0
    return signal,mapping,seqcodes,dict(rough_scale=float(slope),rough_offset=float(offset))

def chunk_starts(mapping,seqcodes):
    hits=mapping[:-1][seqcodes==1];out=[];st=0
    while st<mapping[-1]:
        i=int(np.searchsorted(hits,st))
        if i>=len(hits):break
        hit=int(hits[i]);st=max(0,hit-96);out.append(st);st=st+384-96+1
        if st<=hit:st=hit+1
    return np.array(out,np.int64)

def extract(seq,raw,info,positions):
    sig,mapping,codes,scaling=normalized(seq,raw,info)
    starts=chunk_starts(mapping,codes);hit=mapping[positions]
    # First chunk whose usable downstream context includes the hit.
    ci=np.searchsorted(starts+288,hit,side='left');assert (ci<len(starts)).all()
    st=starts[ci];rel=hit-st
    assert ((rel>=96)|(hit<=96)).all() and (rel<=288).all() and (rel%6==0).all()
    si=np.empty((len(positions),384),np.float32);ki=np.empty((len(positions),9,64),np.uint8)
    padded=np.pad(codes,(4,4),constant_values=4)
    smap=mapping//6
    for j,s in enumerate(st):
        end=min(s+384,len(sig));si[j]=np.resize(sig[s:end],384)
        # Dorado downsamples the sequence-to-signal map by stride ratio 6.
        frames=np.arange(s//6,end//6,dtype=np.int64)
        base_idx=np.clip(np.searchsorted(smap,frames,side='right')-1,0,len(seq)-1)
        enc=np.stack([padded[base_idx+k] for k in range(9)])
        ki[j]=np.take(enc,np.arange(64)%enc.shape[1],axis=1)
    return si,ki,(rel//6).astype(np.int64),scaling

def auxiliary(seq,info,positions):
    """Move-derived dwell and within-event phase, with no Q or modification scores."""
    mv=np.asarray(info['mv'],np.int64)
    mapping=np.r_[np.repeat(np.arange(len(mv)-1)*int(mv[0]),mv[1:]),info['ns']-info['ts']]
    codes=BASE[np.frombuffer(seq.encode(),np.uint8)];starts=chunk_starts(mapping,codes)
    ci=np.searchsorted(starts+288,mapping[positions],side='left');out=np.empty((len(positions),2,64),np.float32)
    for j,s in enumerate(starts[ci]):
        end=min(int(s)+384,int(mapping[-1]));frames=np.arange(s//6,end//6,dtype=np.int64)
        bi=np.clip(np.searchsorted(mapping//6,frames,side='right')-1,0,len(seq)-1)
        duration=np.maximum(mapping[bi+1]-mapping[bi],1)
        a=np.stack([np.log1p(duration)/np.log(7.),np.clip((frames*6-mapping[bi])/duration,0,1)])
        out[j]=np.take(a,np.arange(64)%a.shape[1],axis=1)
    assert np.isfinite(out).all()
    return out
