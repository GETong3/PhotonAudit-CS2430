"""Matched rail samples for one ADC per signed product versus one per 16 products."""
import argparse
import csv
import hashlib
from dataclasses import replace
from pathlib import Path
import numpy as np
from grouped_physics import ps,Receiver,read_cfg,component_rails,seed,dump

TRIALS=((20,20.),(20,13.5),(16,13.5),(20,8.))


def currents(x,w,cfg,key,phase):
    time,edges,q,_=ps._grid(len(x),cfg,'P256',key,0)
    g=ps.p256_nominal_gain(cfg);rx=Receiver(time,cfg);q=q+phase/cfg.rate_hz
    narrow=np.zeros((len(x),16,16));shot=np.zeros_like(narrow);th=np.zeros_like(narrow)
    for i in range(16):
        basis=ps._p256_input_bases(x,i,cfg,time,edges,key)
        for j in range(16):
            ca,cb=ps.port_coefficients(ps._weight_phase(w[j,i],cfg),cfg.weight_er_db,cfg.weight_loss_db)
            add=[];ns=[];nt=[]
            for arm,co in enumerate([ca,cb]):
                cur=np.maximum(co@basis,0)*cfg.responsivity_a_w
                s,h,_=ps._noise_samples(cur,rx,q,cfg,key,2*(16*j+i)+arm)
                add.append(rx.sample(rx.filter(cur),q));ns.append(s);nt.append(h)
            narrow[:,j,i]=(add[0]-add[1])/g;shot[:,j,i]=(ns[0]-ns[1])/g;th[:,j,i]=(nt[0]-nt[1])/g
    return narrow,shot,th


def readout(parts):
    current,shot,thermal=parts
    indiv=current+shot+thermal
    sq=current+shot
    # The shared termination reuses one independent thermal draw per rail and
    # row, without summing the other fifteen identical variance components.
    all_term=indiv.sum(-1)
    shared=sq.sum(-1)+thermal[:,:,0]
    out={}
    for name,v,group in [('G1',indiv,1),('G16_32terminations',all_term,16),('G16_2terminations',shared,16)]:
        step=2*1.015625*(4 if group==16 else 1)/256
        cc=np.rint(v/step);clip=(cc<-128)|(cc>127)
        z=np.clip(cc,-128,127)*step
        out[name]=(z.sum(-1),clip.sum(-1)) if group==1 else (z,clip)
    return out


def run(p,groups):
    _,x,w,k=component_rails(p,read_cfg())
    test=np.tile(np.arange(20)>=4,3)
    pilots=np.random.default_rng(seed(p.stem,'pilot')).uniform(-1,1,(112,16))
    pilots=np.rint(1023*pilots)/1023;pilots=np.vstack([np.repeat(pilots[:1],4,axis=0),pilots])
    truth=(x@w.T)[test];cal=(pilots@w.T)[4:]
    out=[]
    for rate,band in TRIALS:
        cfg=replace(read_cfg(),rate_hz=rate*1e9,rx_hz=band*1e9,reference_delay_s=0.,sample_phase=0.)
        phase=groups[(p.stem,rate,band)]
        baseline=readout(currents(pilots,w,cfg,seed(p.stem,'cal'),phase))
        heldout=readout(currents(x,w,cfg,seed(p.stem,'test'),phase))
        for tag,(yy,cc) in heldout.items():
            pilot=baseline[tag][0][4:]
            slope=((cal-cal.mean(0))*(pilot-pilot.mean(0))).sum(0)/((cal-cal.mean(0))**2).sum(0)
            dc=pilot.mean(0)-slope*cal.mean(0)
            assert min(slope)>.4
            y=(yy[test]-dc)/slope
            out.append(dict(capture=p.stem,block=k,clock=rate,BW=band,topology=tag,dots=truth.size,
                            n_codes=truth.size*(16 if tag=='G1' else 1),clips=int(cc[test].sum()),
                            se=np.sum((y-truth)**2),signed_error=(y-truth).sum(),ref_sq=(truth**2).sum(),
                            phase_UI=phase,mean_gain=slope.mean(),min_gain=slope.min(),
                            source_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path);parser.add_argument('output',type=Path);parser.add_argument('original',type=Path)
    parser.add_argument('layer',type=int);a=parser.parse_args()
    with (a.original/f'L{a.layer:02d}_group_trials.csv').open() as f:
        groups={(d['capture'],int(d['clock']),float(d['BW'])):float(d['phase_UI']) for d in csv.DictReader(f) if d['case']=='matched_two_shared_terms'}
    out=[];files=sorted(a.root.glob(f'L{a.layer:02d}_*_proj.npz'));assert len(files)==7
    for path in files:out+=run(path,groups)
    a.output.mkdir(exist_ok=True,parents=True);dump(a.output/f'L{a.layer:02d}_pair.csv',out)
