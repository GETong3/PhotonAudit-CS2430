"""Timestamped power and cumulative energy on the allocated GPU."""
import csv
import os
import time
import sys
import pynvml as nv

nv.nvmlInit()
ids = [i for i in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if i]
if not ids:
    raise RuntimeError("No CUDA-visible GPU")
handles=[]
for local, allocated in enumerate(ids):
    if allocated.startswith(("GPU-", "MIG-")):
        handles.append(nv.nvmlDeviceGetHandleByUUID(allocated))
    else:
        # Slurm may expose either the allocated subset or all physical devices via NVML.
        index = local if nv.nvmlDeviceGetCount()==len(ids) else int(allocated)
        handles.append(nv.nvmlDeviceGetHandleByIndex(index))
def read(h, fn):
    try: return fn(h)
    except nv.NVMLError: return ""
with open(sys.argv[1],"w", buffering=1) as f:
    w=csv.writer(f)
    w.writerow(["epoch_s","uuid","power_mw","energy_mj","sm_clock_mhz","gpu_util_pct","temperature_c"])
    uuids=[nv.nvmlDeviceGetUUID(h) for h in handles]
    if len(set(uuids)) != len(ids):
        raise RuntimeError("NVML handles resolved to duplicate GPU UUIDs")
    while True:
        for uuid,h in zip(uuids, handles):
            w.writerow([time.time(),uuid,read(h,nv.nvmlDeviceGetPowerUsage),
                        read(h,nv.nvmlDeviceGetTotalEnergyConsumption),
                        read(h,lambda handle:nv.nvmlDeviceGetClockInfo(handle,nv.NVML_CLOCK_SM)),
                        read(h,lambda handle:nv.nvmlDeviceGetUtilizationRates(handle).gpu),
                        read(h,lambda handle:nv.nvmlDeviceGetTemperature(handle,nv.NVML_TEMPERATURE_GPU))])
        time.sleep(.1)
