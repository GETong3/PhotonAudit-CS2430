"""Verify the actual retained BF16 row arithmetic and physical output positions."""
import csv
import os
import re
from pathlib import Path

import torch
from torch.nn import functional as F


def check_model_layouts(groups, side, stamp):
    from pa_timing import run_split
    output=Path(os.environ["PA_RESULT_DIR"])/"layout_checks.csv"
    gen=torch.Generator(device="cuda").manual_seed(4839)
    fields=("model","group","layer_id","M","retained","full","returned_width",
            "gather_relative_rmse","direct_relative_rmse","direct_untouched_absmax")
    with output.open("w",newline="") as f, torch.inference_mode():
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for group, entries in sorted(groups.items()):
            idx=lambda entry:int(re.search(r"\.layers\.(\d+)\.",entry[1].prefix).group(1))
            ordered=sorted(entries,key=idx)
            for index in sorted({0,1,len(ordered)//2,len(ordered)-1}):
                entry=ordered[index]
                layer=entry[1]
                w=layer.pa_retained_weight
                physical=[torch.arange(begin,begin+keep,device=w.device) for begin,_,keep in layer.pa_physical_segments]
                retained=torch.cat(physical)
                nr=retained.numel()
                nn=layer.pa_destination.shape[-1]
                other=torch.ones(nn,device=w.device,dtype=torch.bool)
                other[retained]=False
                for m in range(1,33):
                    x=torch.randn(m,w.shape[1],dtype=w.dtype,device=w.device,generator=gen)
                    ref=F.linear(x,w)[:,:nr].float()
                    scale=ref.square().mean().sqrt()
                    gather=run_split(layer,x,"gather",0,side,stamp)
                    direct=run_split(layer,x,"direct",0,side,stamp)
                    assert gather.shape==direct.shape==(m,nn)
                    def rel(y):
                        return float(((y.index_select(-1,retained).float()-ref).square().mean().sqrt()/scale).item())
                    eg,ed=rel(gather),rel(direct)
                    gap=float(direct[:,other].abs().max().item())
                    if not (eg<=.015 and ed<=.015 and gap==0):
                        raise RuntimeError(f"Returned row mismatch: {layer.prefix} M{m} gather={eg}, direct={ed}, holes={gap}")
                    writer.writerow(dict(model=os.environ["PA_MODEL_KEY"],group=group,layer_id=idx(entry),M=m,
                        retained=nr,full=nn,returned_width=direct.shape[-1],gather_relative_rmse=eg,
                        direct_relative_rmse=ed,direct_untouched_absmax=gap))
                f.flush()
    print(f"PHOTONAUDIT_LAYOUT_CHECK {output}",flush=True)
