"""Physical currents, bandwidth and receive-noise checks for 16-way analog summation.

Run alongside the actual Qwen capture on the trusted CPU cluster. No weight,
activation or prompt array is exported. Kernel modules are identical to the
local PhotonAudit waveform version. Each sampled layer exercises seven actual
projection tiles and three held-out input contexts, after a separate pilot.
"""
import argparse
import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path
import sys
import numpy as np
from photonaudit import tfln_sim as ps
from photonaudit.tfln_causal_receiver_candidate import CausalReceiverCandidate as Receiver
from replay import bf16,normalized

HERE=Path(__file__).resolve().parent
FRACTION=[.5,.9,.99,.999,1.]
FS=4*1.015625
STEP=2*FS/256
OBS=['Irail_max_mA','Icommon_mA','Idiff_abs_mA','Ipd_max_mA']
TRIALS=[(20,20),(20,13.5),(16,13.5),(12,13.5),(20,8)]
# Observed set, supply/clock pairs, receiver-termination variation, electronic mismatch.
CASES=[('matched_two_shared_terms',1.,0.,0.),('sixteen_terminations_per_rail',4.,0.,0.),
       ('plus_one_percent',1.,.01,0.),('extra_10uA_RMS',1.,0.,10e-6),
       ('extra_25uA_RMS',1.,0.,25e-6)]


def dump(path,rows):
    with path.open('w',newline='') as f:
        out=csv.DictWriter(f,rows[0]);out.writeheader();out.writerows(rows)


def read_cfg():
    raw=json.loads((HERE/'grouped_config.json').read_text());raw['noise']=ps.Noise(**raw['noise'])
    return ps.SimConfig(**raw)


def seed(*items):
    return int.from_bytes(hashlib.sha256(('|'.join(map(str,items))).encode()).digest()[:4],'big')


def ports(x,w,cfg,key):
    time,edges,query,_=ps._grid(len(x),cfg,'P256',key,0)
    n=len(w);aa=np.zeros((n,len(time)));bb=np.zeros_like(aa);pmax=np.zeros_like(aa)
    for i in range(16):
        base=ps._p256_input_bases(x,i,cfg,time,edges,key)
        # Bounded working set. Calculate independent detector branches, then
        # add photocurrent by Kirchhoff's law on the matched signal node.
        for j in range(n):
            ca,cb=ps.port_coefficients(ps._weight_phase(w[j,i],cfg),cfg.weight_er_db,cfg.weight_loss_db)
            a=np.maximum(ca@base,0)*cfg.responsivity_a_w;b=np.maximum(cb@base,0)*cfg.responsivity_a_w
            aa[j]+=a;bb[j]+=b;pmax[j]=np.maximum(pmax[j],np.maximum(a,b))
    return time,query,aa,bb,pmax


def samples(rails,offsets,cfg,key):
    time,query,a,b,_=rails;g=ps.p256_nominal_gain(cfg)
    read=Receiver(time,cfg);q=query[:,None]+offsets[None,:]
    shape=(len(query),len(a),len(offsets));d=np.zeros(shape);c=np.zeros(shape);th=np.zeros(shape)
    # Each rail has sixteen independent diode dark currents and one summed
    # shot process. Variances add. Two separate 50-ohm thermal terms form a
    # paired-termination scenario and can be multiplied by sqrt(16) below.
    dark=replace(cfg,dark_current_a=16*cfg.dark_current_a)
    for j,(ip,im) in enumerate(zip(a,b)):
        sp,tp,_=ps._noise_samples(ip,read,q,dark,key,2*j)
        sm,tm,_=ps._noise_samples(im,read,q,dark,key,2*j+1)
        ap=read.sample(read.filter(ip),q)+sp;am=read.sample(read.filter(im),q)+sm
        d[:,j]=(ap-am)/g;c[:,j]=(ap+am)/(2*g);th[:,j]=(tp-tm)/g
    extra=np.random.default_rng(seed(key,'afe')).normal(size=(len(query),len(a),1))
    return d,c,th,extra/g


def round_codes(parts,case,phase=None):
    _,nt,m,n=case;d,c,thermal,extra=parts
    v=d+nt*thermal+m*c+n*extra
    if phase is not None:v=v[:,:,phase]
    codes=np.rint(v/STEP)
    return codes.clip(-128,127)*STEP,(codes<-128)|(codes>127)


def cal(parts,truth,eligible):
    y,_=round_codes(parts,CASES[0]);target=truth[eligible,:,None];y=y[eligible]
    centered=target-target.mean(0);cy=y-y.mean(0)
    gain=(centered*cy).sum(0)/(centered**2).sum(0)
    if np.any(abs(gain)<.15):
        gain=np.where(abs(gain)>.15,gain,np.nan)
    off=y.mean(0)-gain*target.mean(0)
    mse=np.mean(((y-off)/gain-target)**2,axis=(0,1))
    phase=int(np.nanargmin(mse))
    return phase


def fit(parts,truth,eligible,case,phase):
    y,_=round_codes(parts,case,phase);y=y[eligible];t=truth[eligible]
    cen=t-t.mean(0);cy=y-y.mean(0)
    gain=np.sum(cen*cy,0)/np.sum(cen**2,0)
    assert np.all(gain>.4)
    return gain,y.mean(0)-gain*t.mean(0)


def component_rails(path,cfg):
    with np.load(path,allow_pickle=False) as a:
        h,w=bf16(a['h']),bf16(a['w']);dia=a['D'].astype(np.float32)
    nb=w.shape[-1]//16
    wn,_=normalized((w*dia).reshape(16,nb,16),255)
    xn,_=normalized((h/dia).reshape(6,16,nb,16),1023)
    # Conditional static-current surrogate verified by an independent
    # physical arm study C/G=|x|/2. P/G=(|x|+xw)/2 and M/G=(|x|-xw)/2.
    g=ps.p256_nominal_gain(cfg)*1e3
    curr=[];sample=[]
    for k in range(3,6):
        absolute=abs(xn[k]).sum(-1)[:,None,:];diff=(xn[k][:,None]*wn[None]).sum(-1)
        p=.5*(absolute+diff)*g;m=.5*(absolute-diff)*g
        vals={'rail':np.maximum(p,m),'common':absolute*g/2,'abs_diff':abs(diff)*g}
        for name,v in vals.items():
            flat=v.ravel();curr.append(dict(capture=path.stem,context=k,kind=name,values=len(flat),sum_mA=float(flat.sum(dtype=float)),
                **{f'q{q:g}_mA':float(np.quantile(flat,q)) for q in FRACTION}))
    block=seed(path.stem,'single-physical-tile')%nb
    # Stream every chronological held-out position in each of three contexts
    # with repeated initial conditions. Pilot words and data occupy separate time grids.
    for k in range(3,6):sample.append(np.vstack([np.repeat(xn[k,:1,block],4,0),xn[k,:,block]]))
    return curr,np.vstack(sample).astype(float),wn[:,block].astype(float),block


def run(op_path,config):
    current,x,w,block=component_rails(op_path,config)
    tag=op_path.stem; pilot=np.random.default_rng(seed(tag,'pilot')).uniform(-1,1,(112,16))
    pilot=np.rint(1023*pilot)/1023;pilot=np.vstack([np.repeat(pilot[:1],4,0),pilot])
    test_mask=np.tile(np.arange(20)>=4,3);pilot_mask=np.arange(len(pilot))>=4
    true=x@w.T;caltrue=pilot@w.T;rows=[];physical=[];source=[]
    for speed in dict.fromkeys(clock for clock,_ in TRIALS):
        cfg=replace(config,rate_hz=speed*1e9,reference_delay_s=0.,sample_phase=0.)
        train_seed=seed(tag,'cal');test_seed=seed(tag,'test')
        pp=ports(pilot,w,cfg,train_seed);tp=ports(x,w,cfg,test_seed)
        time,q,a,b,pmax=tp
        sym=np.floor(time*cfg.rate_hz).astype(int);ok=(sym>=0)&(sym<len(x));fine_mask=ok&test_mask[sym.clip(0,len(x)-1)]
        if speed==20:
            for name,arr in zip(OBS,(np.maximum(a,b),(a+b)/2,abs(a-b),pmax)):
                v=arr[:,fine_mask]*1e3
                physical.append(dict(capture=tag,block=block,category=name,n_wave_grid=len(v.ravel()),mean_mA=v.mean(),
                                      **{f'q{qq:g}_mA':float(np.quantile(v,qq)) for qq in FRACTION}))
        for _,band in [v for v in TRIALS if v[0]==speed]:
            cfg2=replace(cfg,rx_hz=band*1e9)
            offsets=np.linspace(.40,1.8,57)/cfg2.rate_hz
            pparts=samples(pp,offsets,cfg2,train_seed)
            phase=cal(pparts,caltrue,pilot_mask)
            tparts=samples(tp,offsets[[phase]],cfg2,test_seed)
            for case in CASES:
                slope,dc=fit(pparts,caltrue,pilot_mask,case,phase)
                ys,clip=round_codes(tparts,case,0);scaled=(ys-dc)/slope
                e=(scaled-true)[test_mask]
                rows.append(dict(capture=tag,block=block,clock=speed,BW=band,case=case[0],dots=e.size,
                    phase_UI=offsets[phase]*cfg.rate_hz,ref_sq=float(np.sum(true[test_mask]**2)),
                    se=float(np.sum(e**2)),signed_error=float(e.sum()),clip=int(clip[test_mask].sum()),
                    mean_gain=float(np.mean(slope)),max_abs_preADC_mA=float(np.max(abs(tparts[0][test_mask,:,0]))*ps.p256_nominal_gain(cfg)*1e3)))
    source.append(dict(capture=tag,sha256=hashlib.sha256(op_path.read_bytes()).hexdigest(),block=block,
                       heldout_contexts='3|4|5',positions=48,rows=len(w),training_pilots=112))
    return current,physical,rows,source


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);p.add_argument('layer',type=int)
    args=p.parse_args();args.out.mkdir(exist_ok=True,parents=True);cfg=read_cfg()
    glob=sorted(args.root.glob(f'L{args.layer:02d}_*_proj.npz'));assert len(glob)==7
    tables=[[] for _ in range(4)]
    for fn in glob:
        data=run(fn,cfg)
        for t,d in zip(tables,data):t.extend(d)
        print(fn.stem,flush=True)
    for name,rows in zip(('static_currents','fine_currents','group_trials','inputs'),tables):
        dump(args.out/f'L{args.layer:02d}_{name}.csv',rows)


if __name__=='__main__':main()
