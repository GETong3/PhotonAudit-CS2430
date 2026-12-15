"""vLLM general plugin for numerical replay. For tile and attention modes see docs/measurement.md.

A task-level proxy for one-shot analog optical error. For every ColumnParallelLinear (Llama qkv_proj,
gate_up_proj) and RowParallelLinear (o_proj, down_proj) output, each token's output segment (q, k, v,
gate, up, o, down separately) receives i.i.d. Gaussian noise with standard deviation
PA_NOISE_REL_RMS x that segment's RMS for that token. By default, only tokens of requests that are decoding in
this step (query length 1) are perturbed, so prefill stays exact (GPU), matching the placement.
The lm_head (a vocab embedding layer) is untouched.

PA_NOISE_ATTN_DECODE=0 leaves decode attention exact.

Environment: PA_NOISE_REL_RMS (e.g. 0.026), PA_NOISE_SCOPE (decode | prefill | all), PA_NOISE_SEED,
PA_NOISE_ROW_FRAC (default 1): only the last ROW_FRAC share of each output segment's rows is perturbed and
the rest stays exact -- the GPU + optics row split, where the GPU computes the leading rows of every
projection and the optics the remaining ones (the noise scale is still the whole segment's RMS).
Requires eager execution (--enforce-eager); the patched Python is not meant for graph capture.
I.i.d. noise is a first-order proxy: the measured analog error also has tile-correlated and
calibration components that this does not reproduce.

Probe mode (PA_PROBE=fp8, never perturbs): on every PA_PROBE_EVERY-th decode call of each Linear,
emulates vLLM online FP8 on the decode tokens -- weights E4M3 with one per-tensor scale over the
whole (fused) weight, activations E4M3 with a dynamic scale (per tensor over the whole batch, as
vLLM's Fp8LinearMethod does, and per token for comparison) -- and records, per token and output
segment, rms(y_fp8 - y_exact) / rms(y_exact): the same quantity PA_NOISE_REL_RMS sets. y_exact is
the FP32 product of the BF16 operands. Stats go to PA_PROBE_OUT_<pid>.json every 30 s.

Emulation mode (PA_FP8_EMULATE=w8a8_token | w8a8_tensor | w8a16; overrides noise and probe): runs
every Linear projection as vLLM online FP8 would, on all tokens (prefill and decode), on a GPU that
has no FP8 tensor cores. On a layer's first call its weight is replaced in place by its E4M3 values
under one per-tensor scale sw = amax|W| / 448 (E4M3 values are exact in BF16); activations are
quantized to E4M3 with a dynamic scale sx per token (w8a8_token, what H100/H200 run) or per tensor
(w8a8_tensor), or left BF16 (w8a16). The GEMM of the E4M3-valued BF16 operands is exact per product
with FP32 accumulation, as in the FP8 kernel; the output is then multiplied by sx * sw. The only
difference from the real kernel is one extra BF16 rounding of the GEMM output before the scale
(relative ~0.1%, against ~3% FP8 error).
"""
import json
import logging
import math
import os
import re
import time

import torch

LOG = logging.getLogger("pa_noise")
SIGMA = float(os.environ.get("PA_NOISE_REL_RMS", "0") or 0)
SCOPE = os.environ.get("PA_NOISE_SCOPE", "decode")
if SCOPE not in ("decode", "all", "prefill"):
    raise ValueError(f"PA_NOISE_SCOPE={SCOPE!r}: expected decode, all or prefill")
SELROWS = (os.environ.get("PA_NOISE_SELROWS", "0") or "0") == "1"   # mixed batches: model decode rows only
# Position filter (11-16): first:K noises only tokens at sequence positions < K, from:K only positions >= K, applied on
# top of PA_NOISE_SCOPE (positions from the attention metadata, see _pos_mask). Empty: off.
POS_RAW = os.environ.get("PA_NOISE_POS", "") or ""
OPTQ_RAW = os.environ.get("PA_NOISE_OPTQ", "") or ""   # "XB:WB" magnitude bits of the optics' inputs / weights
OPTQ_LX = OPTQ_LW = 0
if OPTQ_RAW:
    _oq = OPTQ_RAW.split(":")
    if len(_oq) != 2 or not all(v.isdigit() and 2 <= int(v) <= 16 for v in _oq):
        raise ValueError(f"PA_NOISE_OPTQ={OPTQ_RAW!r}: expected XB:WB magnitude bits, e.g. 10:8")
    OPTQ_LX, OPTQ_LW = (2 ** int(v) - 1 for v in _oq)
ADC_RAW = os.environ.get("PA_NOISE_ADC", "") or ""   # "B[:FS]" per-product readout ADC bits and full scale (11-17)
# Codes run from -2^(B-1) to 2^(B-1)-1: with FS = 1 a product of exactly +1 is clipped by one LSB, -1 is not
# (11-19, diag_adc_sat.py). FS in (1, 2] leaves headroom above the +-1 product range (e.g. 8:1.015625, 2 LSB).
ADC_BITS, ADC_FS = 0, 1.0
if ADC_RAW:
    _ad = ADC_RAW.split(":")
    try:
        ADC_BITS, ADC_FS = int(_ad[0]), (float(_ad[1]) if len(_ad) > 1 else 1.0)
    except ValueError:
        ADC_BITS = 0
    if len(_ad) > 2 or not 2 <= ADC_BITS <= 12 or not 0 < ADC_FS <= 2:
        raise ValueError(f"PA_NOISE_ADC={ADC_RAW!r}: expected B[:FS] with 2 <= B <= 12 and 0 < FS <= 2, e.g. 8:1")
ADC_DITHER = (os.environ.get("PA_NOISE_ADC_DITHER", "0") or "0") == "1"   # read noise before the ADC (11-18)
if ADC_DITHER and not ADC_RAW:
    raise ValueError("PA_NOISE_ADC_DITHER=1 needs PA_NOISE_ADC")
ADC_SUBDITHER = (os.environ.get("PA_NOISE_ADC_SUBDITHER", "0") or "0") == "1"   # subtractive dither (11-19)
if ADC_SUBDITHER and not ADC_RAW:
    raise ValueError("PA_NOISE_ADC_SUBDITHER=1 needs PA_NOISE_ADC")
POS_KIND, POS_K = "", 0
if POS_RAW:
    _pk = POS_RAW.split(":")
    if len(_pk) != 2 or _pk[0] not in ("first", "from") or not _pk[1].isdigit():
        raise ValueError(f"PA_NOISE_POS={POS_RAW!r}: expected first:K or from:K")
    POS_KIND, POS_K = _pk[0], int(_pk[1])
SEED = int(os.environ.get("PA_NOISE_SEED", "1234"))
ROW_FRAC = float(os.environ.get("PA_NOISE_ROW_FRAC", "1") or 1)
# Tile-aware model (audit 2026-11-15): std = SIGMA_N * sqrt(sum_b s_x[t,b]^2 s_w[j,b]^2) per output, see _tile_var.
NOISE_MODEL = os.environ.get("PA_NOISE_MODEL", "rms") or "rms"
SIGMA_N_RAW = os.environ.get("PA_NOISE_SIGMA_N", "0") or "0"   # logged verbatim (needed to reproduce the exact input)
SIGMA_N = float(SIGMA_N_RAW)
DIAG_PATH = os.environ.get("PA_NOISE_DIAG", "")
OFFSET = float(os.environ.get("PA_NOISE_OFFSET", "0") or 0)   # rms of the per-row offset residual (normalized units)
OFFSET_BANKS = int(os.environ.get("PA_NOISE_OFFSET_BANKS", "1") or 1)
# shared: one offset vector for every matrix (output row j always on physical row j mod 16, so a row's offset
# has the same sign in every layer); matrix: an independent draw per (layer, projection)
OFFSET_MODE = os.environ.get("PA_NOISE_OFFSET_MODE", "shared") or "shared"
# energy: the waveform residual, common to all rows, beta * (tile input energy) per tile (patch_offset_energy.py)
OFFSET_BETA_RAW = os.environ.get("PA_NOISE_OFFSET_BETA", "0") or "0"   # logged verbatim
OFFSET_BETA = float(OFFSET_BETA_RAW)
# cell: per-cell leakage with independent coupler errors (patch_offset_cell.py, audit 11.10)
CELL_SIGMA_RAW = os.environ.get("PA_NOISE_CELL_SIGMA", "0") or "0"   # logged verbatim
CELL_SIGMA = float(CELL_SIGMA_RAW)
CELL_DS = float(os.environ.get("PA_NOISE_CELL_DS", "0.005") or 0.005)
CELL_MAP = os.environ.get("PA_NOISE_CELL_MAP", "rowblock") or "rowblock"
CELL_REMAP = (os.environ.get("PA_NOISE_CELL_REMAP", "0") or "0") == "1"
CELL_SEED = int(os.environ.get("PA_NOISE_CELL_SEED", "0") or 0) or SEED + 104729
# calibration of the cell leakage: none, row (per physical row) or const (one constant); res = residual fraction
CELL_CAL = os.environ.get("PA_NOISE_CELL_CAL", "none") or "none"
CELL_CALRES = float(os.environ.get("PA_NOISE_CELL_CALRES", "0.04") or 0.04)
# 1: batched rowblock path when a call has <= 256 tokens (decode); same sum, reordered (patch_cell_fast.py)
CELL_FAST = (os.environ.get("PA_NOISE_CELL_FAST", "0") or "0") == "1"
# 1: cache only s_w (bf16, built in row chunks) and square it per call; for models whose weights fill the GPU
LOWMEM = (os.environ.get("PA_NOISE_LOWMEM", "0") or "0") == "1"
# v3 engine (12-04, notes/mainline2_v3_2026-12-04.md): k x k optical tiles instead of 16 x 16 (PA_NOISE_TILE), a fixed
# input-channel order per projection (PA_NOISE_ORDER: npz from scripts/make_order.py; changes only which channels share a
# tile, so only the encoding scales), and noise on the prefill attention products (PA_NOISE_ATTN=1): QK^T with K as the
# tile weights and PV with V as the tile weights, both with the same per-product sigma_n as the projections.
TILE = int(os.environ.get("PA_NOISE_TILE", "16") or 16)
ORDER_PATH = os.environ.get("PA_NOISE_ORDER", "") or ""
ATTN = (os.environ.get("PA_NOISE_ATTN", "0") or "0") == "1"
ATTN_MEM_GB = float(os.environ.get("PA_NOISE_ATTN_MEM_GB", "1") or 1)
# attention diagnosis (12-05): separate sigma for the attention tiles, which product gets noise, projection noise off
ATTN_SIGMA_RAW = os.environ.get("PA_NOISE_ATTN_SIGMA", "") or ""
ATTN_PARTS = os.environ.get("PA_NOISE_ATTN_PARTS", "both") or "both"          # both | qk | pv
PROJ = (os.environ.get("PA_NOISE_PROJ", "1") or "1") != "0"                  # 0: no projection noise (attention only)
_SIG_A = float(ATTN_SIGMA_RAW) if ATTN_SIGMA_RAW else SIGMA_N
SIG_QK = _SIG_A if ATTN_PARTS in ("both", "qk") else 0.0
SIG_PV = _SIG_A if ATTN_PARTS in ("both", "pv") else 0.0   # budget for the materialized scores
# attention fixes (12-05), both exact digital steps on the sidecar die that only change the optical encoding scales:
# PA_NOISE_QK_ROT=1: q and k (after RoPE) are multiplied by the same orthogonal matrix R = diag(random signs) * Hadamard
#   before they enter the QK^T tiles, so q.k is unchanged but the few large low-frequency channels are spread over the
#   head dim and the per-block maxima shrink.
# PA_NOISE_PV_TAU=tau: softmax probabilities above tau (at most 1/tau keys per query row, e.g. the attention sink) are
#   multiplied with V digitally; only the remaining probabilities are encoded on the PV tiles. The V tile scales still
#   cover all keys (V is loaded before p is known).
QK_ROT = (os.environ.get("PA_NOISE_QK_ROT", "0") or "0") != "0"
PV_TAU = float(os.environ.get("PA_NOISE_PV_TAU", "0") or 0)
# PA_NOISE_PROJ_ROT=1 (12-05): the same idea for the projections (QuaRot-style): each projection input x is multiplied by
#   a fixed orthogonal R (block-diagonal signed Hadamard, blocks of min(1024, largest power of two dividing n)) on the
#   sidecar, and the tile weights are W R (rotated once, offline), so W x is unchanged; only the encoding scales change.
#   With PA_FP8_EMULATE (w8a8_token / w8a8_tensor / w8a16, scope all) it gives the FP8 control with the same rotation
#   (12-05): W R is quantized to E4M3 (per-tensor scale) and x R is quantized (per token / per tensor) or kept BF16.
PROJ_ROT = (os.environ.get("PA_NOISE_PROJ_ROT", "0") or "0") != "0"
# PA_NOISE_DAC_ENOB=b (12-06): error of the input DACs that drive the optics' streamed operand, b effective bits. Two-rail
#   inputs as in the offline model (notes data_2026-12-04/adc_range/adc_dac.py): each rail spans the operand's TILE-block
#   absmax s, so a signed input gets Gaussian error with sigma = s * sqrt(2 * 4^-b / 12). One draw per input element and
#   token, shared by every output that the element feeds (as in the offline model). Projections: the error reaches the
#   outputs as W dx (W the tile weights); attention: on q in QK^T (after the optional rotation) and on the tile-encoded p
#   in PV (K and V sit in the weight cells). Own random stream (seed + 7919): the other noise draws are the same as
#   without it, so runs with and without the DAC error differ only by that error.
DAC_RAW = os.environ.get("PA_NOISE_DAC_ENOB", "") or ""
DAC_ENOB = float(DAC_RAW) if DAC_RAW else 0.0
DAC_SIG = (2.0 * 4.0 ** -DAC_ENOB / 12.0) ** 0.5 if DAC_ENOB > 0 else 0.0
# 12-08 (external audit 3.1 / 3.2 / 3.4): explicit TILE x TILE tile model of the v3 engine (any TILE; the 16-tile ADC /
# OPTQ / offset / cell options above are mainline 1 and unchanged). It acts on the encoded operands (diagonal, channel
# order, rotations), each normalized by its TILE-block absmax (x_hat, w_hat in [-1, 1]). One tile row sums TILE products on
# one detector node and is one ADC read: P = sum_c x_hat[c] w_hat[r, c], in product units. Projections (classes qkv, o,
# gu, down: x streamed, W in the cells), QK^T (class qk: rotated q streamed, rotated K in the cells; tile rows = keys) and
# PV (class pv: tile-encoded p streamed, V in the cells; tile rows = head dims, columns = keys).
#   PA_NOISE_TADC = r | qkv:r/o:r/gu:r/down:r/qk:r/pv:r (all six; '/' and ':' because --export and --env split on
#     commas): ADC full scale +-r per class, product units. Each read: y = P' + N(0, s^2) with s^2 = sigma_a^2 + the ADC
#     excess noise, then a nominal-bit quantizer over +-r with two codes of headroom (PA_NOISE_TADC_BITS, default 10; the
#     model of adc_range.py: extra Gaussian so that the total quantizer error matches PA_NOISE_TADC_ENOB, default 9.4, the
#     photonic ADC of noise3.py). P' = P with the static errors below. sigma_a = PA_NOISE_SIGMA_N (attention:
#     PA_NOISE_ATTN_SIGMA if set), which with PA_NOISE_TADC is the analog part only (noise3.terms without the ADC term).
#     The output error sum_b s_x s_w (code * LSB - P) replaces the aggregate Gaussian of the tile model.
#   PA_NOISE_WQ = bits: cell values (W, K, V) rounded to 2^(bits-1) - 1 levels per sign of their TILE-block absmax.
#   PA_NOISE_CELL48 = s: static multiplicative error of every physical cell, N(0, s^2) (residual after calibration),
#     fixed per bank, cell row and cell column, whatever value is written into the cell.
#   PA_NOISE_ROWOFF48 = s: static offset of every physical tile row (detector pair), N(0, s^2) product units per read.
#   PA_NOISE_BANKS48 (default 90) banks with independent maps; a tile goes to bank hash(layer, matrix, tile row block,
#     tile column block). PA_NOISE_STATIC_SEED (default SEED + 31337); the maps are drawn the same way for any s.
#   Without PA_NOISE_TADC the static errors enter exactly (GEMMs on the error of the stored values) and the analog noise
#   stays the aggregate Gaussian; with it they enter the ADC input.
#   PA_NOISE_TADC_DIAG = path: per class and layer, reads with |P| above 4 6 8 12 16 24 32 48 (P exact: no noise, no static
#     error), all reads, max |P|, clipped reads, and the PV routing counts; JSON to path_<pid>.json every 30 s. With or
#     without PA_NOISE_TADC (without it the outputs do not change). PA_NOISE_TADC_DIAG_EVERY = k: count every k-th call
#     of each layer only (default 1). PA_NOISE_TADC_MEM_GB (default 1): per-tile tensors of one projection chunk.
# PA_NOISE_PV_ONEPASS=1|2 (audit 3.2): the PV split by a one-pass (FlashAttention-order) rule. Keys come in TILE-key
#   blocks; m = the running max of the logits over the blocks up to and including key j's block, l = the running softmax
#   sum over the same keys (relative to m), both kept by a one-pass kernel. Rule 1 (A): key j goes to the digital units if
#   exp(s_j - m) > PA_NOISE_PV_TAU. Rule 2 (B): if exp(s_j - m) / l > PA_NOISE_PV_TAU. Both include every key with final
#   p > tau (p = exp(s_j - m_final) / l_final <= rule B <= rule A). With PA_NOISE_TADC_DIAG and PA_NOISE_PV_TAU the counts
#   of both rules are recorded in every run (the split in use is the two-pass p > tau unless PA_NOISE_PV_ONEPASS is set).
TADC_CLASSES = ("qkv", "o", "gu", "down", "qk", "pv")
TADC_RAW = os.environ.get("PA_NOISE_TADC", "") or ""
TADC_R = {}
if TADC_RAW:
    try:
        if ":" in TADC_RAW:
            TADC_R = {c: float(v) for c, v in (kv.split(":") for kv in TADC_RAW.split("/"))}
        else:
            TADC_R = {c: float(TADC_RAW) for c in TADC_CLASSES}
    except ValueError:
        TADC_R = {}
    if sorted(TADC_R) != sorted(TADC_CLASSES) or not all(0 < v <= 1024 for v in TADC_R.values()):
        raise ValueError(f"PA_NOISE_TADC={TADC_RAW!r}: expected one range r > 0 or all of "
                         "qkv:r/o:r/gu:r/down:r/qk:r/pv:r")
TADC_ENOB = float(os.environ.get("PA_NOISE_TADC_ENOB", "9.4") or 9.4)
TADC_BITS = int(os.environ.get("PA_NOISE_TADC_BITS", "10") or 10)
if TADC_R and not (2 <= TADC_BITS <= 24 and 0 < TADC_ENOB <= TADC_BITS):
    raise ValueError(f"PA_NOISE_TADC_BITS={TADC_BITS} / PA_NOISE_TADC_ENOB={TADC_ENOB}: need 0 < ENOB <= BITS <= 24")
TADC_MEM_GB = float(os.environ.get("PA_NOISE_TADC_MEM_GB", "1") or 1)
WQ_RAW = os.environ.get("PA_NOISE_WQ", "") or ""
WQ_L = 2 ** (int(WQ_RAW) - 1) - 1 if WQ_RAW and WQ_RAW != "0" else 0
CELL48_RAW = os.environ.get("PA_NOISE_CELL48", "0") or "0"
CELL48 = float(CELL48_RAW)
ROWOFF48_RAW = os.environ.get("PA_NOISE_ROWOFF48", "0") or "0"
ROWOFF48 = float(ROWOFF48_RAW)
BANKS48 = int(os.environ.get("PA_NOISE_BANKS48", "90") or 90)
STATIC_SEED = int(os.environ.get("PA_NOISE_STATIC_SEED", "0") or 0) or int(os.environ.get("PA_NOISE_SEED", "1234")) + 31337
STATIC48 = WQ_L > 0 or CELL48 > 0 or ROWOFF48 > 0
TDIAG_PATH = os.environ.get("PA_NOISE_TADC_DIAG", "") or ""
TDIAG_EVERY = max(1, int(os.environ.get("PA_NOISE_TADC_DIAG_EVERY", "1") or 1))
PV_ONEPASS = int(os.environ.get("PA_NOISE_PV_ONEPASS", "0") or 0)
# 12-09 (plugins_1209): PA_NOISE_ATTN_DECODE=0 leaves the attention of the decode rows (query length 1) exact: the
# system in which decode attention stays on the GPU (it reads the whole KV cache per token, so the optics would not
# speed it up) and only the decode projections run on the engine (they still get noise with PA_NOISE_SCOPE=all).
# Prefill attention keeps its noise. A call with decode rows only then skips _attn_noise at once (no K/V recompute).
# Default 1: decode attention noisy as before (with SCOPE=all).
ATTN_DEC = (os.environ.get("PA_NOISE_ATTN_DECODE", "1") or "1") != "0"
# 12-09 (plugins_1209b): with PA_NOISE_SCOPE=all and decode attention noisy (PA_NOISE_ATTN_DECODE=1, the D1 system)
# the attention of the decode rows (one query row with a context) of all requests in a call is recomputed in batched
# passes (_attn_decode_batch) instead of request by request: same formulas, and the same random draws in the same
# order when a call has decode rows only (with prefill rows in the same call the decode rows draw first). Outputs
# equal the per-request loop up to float rounding (12-08 attn_bench: 1 bf16 ulp in a few elements). Only for the
# aggregate-Gaussian attention model: not with PA_NOISE_TADC / WQ / CELL48 / ROWOFF48 / TADC_DIAG / DAC_ENOB /
# PV_ONEPASS (those calls keep the loop). PA_NOISE_ATTN_DECBATCH=0 keeps the per-request loop (= plugins_1209).
DECBATCH = (os.environ.get("PA_NOISE_ATTN_DECBATCH", "1") or "1") != "0"
if PV_ONEPASS not in (0, 1, 2):
    raise ValueError(f"PA_NOISE_PV_ONEPASS={PV_ONEPASS}: expected 0, 1 (exp(s - m) > tau) or 2 (exp(s - m) / l > tau)")
TSIM = bool(TADC_R) or STATIC48 or bool(TDIAG_PATH)
TDIAG_THR = (4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0)
_TD = {"stats": {}, "last": 0.0}
_ROT = {}
_ORDER = {}
_OFFS = {}
if NOISE_MODEL not in ("rms", "tile"):
    raise ValueError(f"PA_NOISE_MODEL={NOISE_MODEL!r}: expected rms or tile")
if OFFSET_MODE not in ("shared", "matrix", "energy", "cell"):
    raise ValueError(f"PA_NOISE_OFFSET_MODE={OFFSET_MODE!r}: expected shared, matrix, energy or cell")
if CELL_MAP not in ("rowblock", "interleave"):
    raise ValueError(f"PA_NOISE_CELL_MAP={CELL_MAP!r}: expected rowblock or interleave")
if CELL_CAL not in ("none", "row", "const"):
    raise ValueError(f"PA_NOISE_CELL_CAL={CELL_CAL!r}: expected none, row or const")
if OFFSET_MODE in ("energy", "cell") and float(os.environ.get("PA_NOISE_OFFSET", "0") or 0) != 0:
    raise ValueError("PA_NOISE_OFFSET_MODE=energy/cell take PA_NOISE_OFFSET_BETA, not PA_NOISE_OFFSET")
ACTIVE = SIGMA > 0 if NOISE_MODEL == "rms" else (SIGMA_N > 0 or float(os.environ.get("PA_NOISE_OFFSET", "0") or 0) > 0
                                                  or (OFFSET_MODE in ("energy", "cell") and OFFSET_BETA != 0))
if DAC_ENOB < 0 or (DAC_ENOB > 0 and NOISE_MODEL != "tile"):
    raise ValueError(f"PA_NOISE_DAC_ENOB={DAC_RAW!r}: needs PA_NOISE_MODEL=tile and a positive number of bits")
ACTIVE = ACTIVE or DAC_ENOB > 0
DAC_QK = DAC_ENOB > 0 and ATTN_PARTS in ("both", "qk")
DAC_PV = DAC_ENOB > 0 and ATTN_PARTS in ("both", "pv")
GROUP_OF = {"qkv_proj": "qkv", "o_proj": "o", "gate_up_proj": "gu", "down_proj": "down"}
_DIAG = {}
if not 2 <= TILE <= 1024:
    raise ValueError(f"PA_NOISE_TILE={TILE}: expected 2..1024")
if (TILE != 16 or ORDER_PATH or ATTN) and NOISE_MODEL != "tile":
    raise ValueError("PA_NOISE_TILE / PA_NOISE_ORDER / PA_NOISE_ATTN need PA_NOISE_MODEL=tile")
if (TILE != 16 or ORDER_PATH) and (OFFSET != 0 or OFFSET_BETA != 0 or ADC_RAW or OPTQ_RAW):
    raise ValueError("the offset / cell, ADC and OPTQ models assume natural-order 16 x 16 tiles: not with PA_NOISE_TILE "
                     "or PA_NOISE_ORDER (for TILE x TILE tiles use PA_NOISE_TADC / WQ / CELL48 / ROWOFF48)")
if TSIM and (NOISE_MODEL != "tile" or OFFSET != 0 or OFFSET_BETA != 0 or ADC_RAW or OPTQ_RAW or ROW_FRAC != 1.0):
    raise ValueError("PA_NOISE_TADC / WQ / CELL48 / ROWOFF48 / TADC_DIAG need PA_NOISE_MODEL=tile, ROW_FRAC=1 and none of "
                     "the 16-tile offset, cell, ADC or OPTQ options")
if WQ_RAW and WQ_RAW != "0" and not 2 <= int(WQ_RAW) <= 16:
    raise ValueError(f"PA_NOISE_WQ={WQ_RAW!r}: expected 2..16 bits")
if CELL48 < 0 or ROWOFF48 < 0 or BANKS48 < 1:
    raise ValueError("PA_NOISE_CELL48 / ROWOFF48 must be >= 0 and PA_NOISE_BANKS48 >= 1")
if PV_ONEPASS and float(os.environ.get("PA_NOISE_PV_TAU", "0") or 0) <= 0:
    raise ValueError("PA_NOISE_PV_ONEPASS needs PA_NOISE_PV_TAU > 0")
if TADC_R and (os.environ.get("PA_NOISE_ATTN_PARTS", "both") or "both") != "both":
    raise ValueError("PA_NOISE_TADC models both attention products: PA_NOISE_ATTN_PARTS must be both")
ACTIVE = ACTIVE or TSIM
if ATTN and (SCOPE == "decode" or POS_KIND == "first"):
    raise ValueError("PA_NOISE_ATTN models the optical prefill: needs PA_NOISE_SCOPE prefill or all, and no first:K")
if not 0.0 <= ROW_FRAC <= 1.0:
    raise ValueError(f"PA_NOISE_ROW_FRAC={ROW_FRAC}: expected a share in [0, 1]")
# Layer selection by module prefix (e.g. model.layers.0.mlp.down_proj); '|'-separated substrings.
EXCLUDE = [x for x in os.environ.get("PA_NOISE_EXCLUDE", "").split("|") if x]
INCLUDE = [x for x in os.environ.get("PA_NOISE_INCLUDE", "").split("|") if x]
_state = {"gen": None, "ctx": None, "n": None, "mask": None, "calls": 0, "tok": 0, "noised": 0,
          "ratio_sum": 0.0, "ratio_n": 0}
PROBE = os.environ.get("PA_PROBE", "")
PROBE_EVERY = max(1, int(os.environ.get("PA_PROBE_EVERY", "16") or 16))
PROBE_OUT = os.environ.get("PA_PROBE_OUT", "")
FP8_MAX = 448.0
SEG_NAMES = {"qkv_proj": ("q", "k", "v"), "gate_up_proj": ("gate", "up"), "o_proj": ("o",), "down_proj": ("down",)}
VARIANTS = ("w8a16", "w8a8_tensor", "w8a8_tensor_dec", "w8a8_token")
HIST_EDGES = [10 ** (-4 + 0.05 * i) for i in range(81)]  # 1e-4 .. 1 (log bins) for the per-token ratio
_probe = {"stats": {}, "n": 0, "last_dump": 0.0}
EMULATE = os.environ.get("PA_FP8_EMULATE", "")
if EMULATE not in ("", "w8a8_token", "w8a8_tensor", "w8a16", "w8a16_block", "w8a8_block"):
    raise ValueError(f"PA_FP8_EMULATE={EMULATE!r}: expected w8a8_token, w8a8_tensor, w8a16, w8a16_block or w8a8_block")
EMU_SCOPE = os.environ.get("PA_FP8_EMULATE_SCOPE", "all") or "all"   # prefill: FP8 prefill + noisy decode
if EMU_SCOPE not in ("all", "prefill", "decode"):
    raise ValueError(f"PA_FP8_EMULATE_SCOPE={EMU_SCOPE!r}: expected all or prefill")
if EMULATE.endswith("_block") and EMU_SCOPE != "all":
    raise ValueError("block-wise FP8 emulation is implemented for PA_FP8_EMULATE_SCOPE=all only")
if EMU_SCOPE == "decode" and EMULATE and EMULATE not in ("w8a16", "w8a8_token"):
    raise ValueError("PA_FP8_EMULATE_SCOPE=decode supports w8a16 and w8a8_token")
if EMU_SCOPE in ("prefill", "decode") and EMULATE and SCOPE != "decode":
    raise ValueError("PA_FP8_EMULATE_SCOPE=prefill needs PA_NOISE_SCOPE=decode")
_emu = {"layers": 0, "calls": 0, "tokens": 0, "skipped": 0}
DEC_EMULATE = os.environ.get("PA_FP8_DECODE", "") or ""        # FP8 on decode rows too (with EMU_SCOPE=prefill)
DEC_ROW_FRAC = float(os.environ.get("PA_FP8_DECODE_ROW_FRAC", "1") or 1)
if DEC_EMULATE:
    if DEC_EMULATE not in ("w8a16", "w8a8_token"):
        raise ValueError(f"PA_FP8_DECODE={DEC_EMULATE!r}: expected w8a16 or w8a8_token")
    if not (EMULATE and EMU_SCOPE == "prefill"):
        raise ValueError("PA_FP8_DECODE needs PA_FP8_EMULATE set and PA_FP8_EMULATE_SCOPE=prefill")
    if not 0.0 < DEC_ROW_FRAC <= 1.0:
        raise ValueError(f"PA_FP8_DECODE_ROW_FRAC={DEC_ROW_FRAC}: expected a share in (0, 1]")


def _generator(device):
    if _state["gen"] is None:
        _state["gen"] = torch.Generator(device=device)
        _state["gen"].manual_seed(SEED)
    return _state["gen"]


def _decode_mask(num_tokens, device):
    if SCOPE == "all":
        return torch.ones(num_tokens, dtype=torch.bool, device=device)
    try:
        from vllm.forward_context import get_forward_context
        ctx = get_forward_context()
    except Exception:  # no forward context (startup profiling): leave exact
        return None
    if _state["ctx"] is ctx and _state["n"] == num_tokens:
        return _state["mask"]
    md = ctx.attn_metadata
    if isinstance(md, list):
        md = md[0] if md else None
    if isinstance(md, dict):
        md = next(iter(md.values()), None)
    if md is None or getattr(md, "query_start_loc", None) is None:
        mask = None
    else:
        qsl = md.query_start_loc.to(device)
        qlen = qsl[1:] - qsl[:-1]
        req = torch.repeat_interleave(torch.arange(qlen.numel(), device=device), qlen)
        dec = qlen[req] == 1
        mask = torch.zeros(num_tokens, dtype=torch.bool, device=device)
        k = min(num_tokens, dec.numel())
        mask[:k] = dec[:k]
    _state.update(ctx=ctx, n=num_tokens, mask=mask)
    return mask


def _pos_mask(num_tokens, device):
    """PA_NOISE_POS: rows whose position in their sequence passes the filter. Position = seq_len - query_len + offset
    within the query (attention metadata: query_start_loc; seq_lens counts the tokens including this step's).
    Cached per forward pass; raises if the metadata lacks the fields."""
    from vllm.forward_context import get_forward_context
    try:
        ctx = get_forward_context()
    except Exception:  # no forward context (startup profiling): leave exact
        return None
    if _state.get("pctx") is ctx and _state.get("pn") == num_tokens:
        return _state["pmask"]
    md = ctx.attn_metadata
    if isinstance(md, list):
        md = md[0] if md else None
    if isinstance(md, dict):
        md = next(iter(md.values()), None)
    if md is None:   # startup profiling / dummy run (12-04 fix: with SCOPE=all this used to raise and kill the server)
        return None
    if getattr(md, "query_start_loc", None) is None or getattr(md, "seq_lens", None) is None:
        raise RuntimeError("pa_noise: PA_NOISE_POS needs attn_metadata with query_start_loc and seq_lens")
    qsl = torch.as_tensor(md.query_start_loc, device=device).long()
    qlen = qsl[1:] - qsl[:-1]
    sl = torch.as_tensor(md.seq_lens, device=device).long()[: qlen.numel()]
    req = torch.repeat_interleave(torch.arange(qlen.numel(), device=device), qlen)
    pos = sl[req] - qlen[req] + torch.arange(req.numel(), device=device) - qsl[:-1][req]
    keep = pos < POS_K if POS_KIND == "first" else pos >= POS_K
    m = torch.zeros(num_tokens, dtype=torch.bool, device=device)
    k = min(num_tokens, keep.numel())
    m[:k] = keep[:k]
    if _state.get("plog", 0) < 5 and pos.numel():
        _state["plog"] = _state.get("plog", 0) + 1
        LOG.warning("pa_noise: pos filter %s: %d of %d rows kept, positions %d..%d, %d requests",
                    POS_RAW, int(m.sum()), num_tokens, int(pos.min()), int(pos.max()), qlen.numel())
    ns = int(m.sum())
    _state.update(pctx=ctx, pn=num_tokens, pmask=m, pstats=(ns > 0, ns == num_tokens, ns))
    return m


def _optq(layer, out, x_in, mask):
    """PA_NOISE_OPTQ: the optics' rows of the masked (decode) tokens recomputed from quantized operands (see top)."""
    w = getattr(layer, "weight", None)
    bias_inside = getattr(layer, "bias", None) is not None and not getattr(layer, "skip_bias_add", False)
    if x_in is None or w is None or w.dim() != 2 or x_in.dim() != 2 or bias_inside or w.shape[1] % 16:
        return out
    dec = mask.nonzero().flatten()
    if not dec.numel():
        return out
    rows = getattr(layer, "_pa_optq_rows", None)
    if rows is None or rows.device != out.device:
        sizes = getattr(layer, "output_partition_sizes", None) or [w.shape[0]]
        if sum(sizes) != w.shape[0]:
            sizes = [w.shape[0]]
        parts, start = [], 0
        for sz in sizes:
            k = int(round(ROW_FRAC * sz))
            parts.append(torch.arange(start + sz - k, start + sz, device=out.device))
            start += sz
        rows = torch.cat(parts)
        layer._pa_optq_rows = rows
    if not rows.numel():
        return out
    d = getattr(layer, "_pa_diag", False)
    if d is False:
        d = _diag_for(layer, w.device)
        layer._pa_diag = d
    with torch.no_grad():
        x = x_in[dec].float()
        if d is not None:
            x = x / d[None, :]
        t, k = x.shape
        xt = x.view(t, k // 16, 16)
        sx = xt.abs().amax(-1, keepdim=True).clamp_min(1e-30)
        qx = (torch.round(xt / sx * OPTQ_LX) / OPTQ_LX * sx).view(t, k)
        od = out[dec]
        for r0 in range(0, rows.numel(), 4096):
            rr = rows[r0:r0 + 4096]
            wr = w[rr].float()
            if d is not None:
                wr = wr * d[None, :]
            wt = wr.view(rr.numel(), k // 16, 16)
            sw = wt.abs().amax(-1, keepdim=True).clamp_min(1e-30)
            qw = (torch.round(wt / sw * OPTQ_LW) / OPTQ_LW * sw).view(rr.numel(), k)
            od[:, rr] = (qx @ qw.t()).to(out.dtype)
            del wr, wt, sw, qw
        out = out.clone() if out.data_ptr() == x_in.data_ptr() else out
        out[dec] = od
    _state["optq_calls"] = _state.get("optq_calls", 0) + 1
    return out


def _adcq(layer, out, x_in, mask):
    """PA_NOISE_ADC: the optics rows of the masked (decode) tokens recomputed product by product as read out (see top)."""
    w = getattr(layer, "weight", None)
    bias_inside = getattr(layer, "bias", None) is not None and not getattr(layer, "skip_bias_add", False)
    if x_in is None or w is None or w.dim() != 2 or x_in.dim() != 2 or bias_inside or w.shape[1] % 16:
        return out
    dec = mask.nonzero().flatten()
    if not dec.numel():
        return out
    rows = getattr(layer, "_pa_optq_rows", None)
    if rows is None or rows.device != out.device:
        sizes = getattr(layer, "output_partition_sizes", None) or [w.shape[0]]
        if sum(sizes) != w.shape[0]:
            sizes = [w.shape[0]]
        parts, start = [], 0
        for sz in sizes:
            k = int(round(ROW_FRAC * sz))
            parts.append(torch.arange(start + sz - k, start + sz, device=out.device))
            start += sz
        rows = torch.cat(parts)
        layer._pa_optq_rows = rows
    if not rows.numel():
        return out
    d = getattr(layer, "_pa_diag", False)
    if d is False:
        d = _diag_for(layer, w.device)
        layer._pa_diag = d
    step = 2.0 * ADC_FS / 2 ** ADC_BITS
    lo, hi = -(2 ** (ADC_BITS - 1)), 2 ** (ADC_BITS - 1) - 1
    with torch.no_grad():
        x = x_in[dec].float()
        if d is not None:
            x = x / d[None, :]
        t, k = x.shape
        nb = k // 16
        xt = x.view(t, nb, 16)
        sx = xt.abs().amax(-1, keepdim=True).clamp_min(1e-30)
        xn = xt / sx
        if OPTQ_LX:
            xn = torch.round(xn * OPTQ_LX) / OPTQ_LX
        xn = xn.to(torch.float16)
        od = out[dec]
        rc = max(1, min(rows.numel(), (1 << 25) // max(1, t * k)))   # ~33M products per chunk
        for r0 in range(0, rows.numel(), rc):
            rr = rows[r0:r0 + rc]
            wr = w[rr].float()
            if d is not None:
                wr = wr * d[None, :]
            wt = wr.view(rr.numel(), nb, 16)
            sw = wt.abs().amax(-1, keepdim=True).clamp_min(1e-30)
            wn = wt / sw
            if OPTQ_LW:
                wn = torch.round(wn * OPTQ_LW) / OPTQ_LW
            p = xn[:, None] * wn.to(torch.float16)[None]              # (t, r, nb, 16) normalized products
            if ADC_DITHER:                                             # per-product read noise, sigma_n / 4
                p.add_(torch.randn(p.shape, generator=_generator(p.device), device=p.device, dtype=p.dtype),
                       alpha=SIGMA_N / 4.0)
            if ADC_SUBDITHER:                                          # known uniform +-1/2 LSB offset before the ADC,
                p = p.float().mul_(1.0 / step)                         # removed after: the rounding error becomes
                u = torch.rand(p.shape, generator=_generator(p.device), device=p.device, dtype=p.dtype).sub_(0.5)
                p.add_(u).round_().clamp_(lo, hi).sub_(u)              # uniform and independent of the signal
                del u
            else:
                p.mul_(1.0 / step).round_().clamp_(lo, hi)            # ADC codes
            acc = p.sum(-1, dtype=torch.float32) * (sx.view(t, 1, nb) * sw.view(1, rr.numel(), nb))
            od[:, rr] = (acc.sum(-1) * step).to(out.dtype)
            del p, acc, wr, wt, sw, wn
        out = out.clone() if out.data_ptr() == x_in.data_ptr() else out
        out[dec] = od
    _state["adc_calls"] = _state.get("adc_calls", 0) + 1
    _state["adc_dithered"] = ADC_DITHER
    return out


def _selected(layer):
    flag = getattr(layer, "_pa_noise_on", None)
    if flag is None:
        name = getattr(layer, "prefix", "") or ""
        flag = (not INCLUDE or any(x in name for x in INCLUDE)) and not any(x in name for x in EXCLUDE)
        layer._pa_noise_on = flag
        _state.setdefault("layers_on", 0)
        _state.setdefault("layers_off", 0)
        _state["layers_on" if flag else "layers_off"] += 1
    return flag


def _diag_for(layer, device):
    if not DIAG_PATH:
        return None
    if "arrays" not in _DIAG:
        import numpy as np
        with np.load(DIAG_PATH) as z:
            _DIAG["arrays"] = {k: z[k] for k in z.files if k.startswith("D_L")}
    name = getattr(layer, "prefix", "") or ""
    m = re.search(r"layers\.(\d+)\.\w+\.(\w+)$", name)
    if not m or m.group(2) not in GROUP_OF:
        raise RuntimeError(f"pa_noise: no diagonal for layer {name!r}")
    key = f"D_L{int(m.group(1)):02d}_{GROUP_OF[m.group(2)]}"
    return torch.as_tensor(_DIAG["arrays"][key], dtype=torch.float32, device=device)


def _offsets(device, layer=None):
    """Per-row offset residuals c[bank, physical row] (see OFFSET_MODE)."""
    if OFFSET_MODE == "shared":
        if "c" not in _OFFS:
            g = torch.Generator(device="cpu")
            g.manual_seed(SEED + 7919)
            _OFFS["c"] = (torch.randn(OFFSET_BANKS, 16, generator=g) * OFFSET).to(device)
        return _OFFS["c"]
    name = getattr(layer, "prefix", "") or ""
    if name not in _OFFS:
        m = re.search(r"layers\.(\d+)\.\w+\.(\w+)$", name)
        if not m or m.group(2) not in GROUP_OF:
            raise RuntimeError(f"pa_noise: no offset index for layer {name!r}")
        idx = 1 + 4 * int(m.group(1)) + list(GROUP_OF).index(m.group(2))
        g = torch.Generator(device="cpu")
        g.manual_seed(SEED + 7919 + idx)
        _OFFS[name] = (torch.randn(OFFSET_BANKS, 16, generator=g) * OFFSET).to(device)
    return _OFFS[name]


def _cell_m(device):
    """Per-cell leakage multipliers m[bank, row, column] of one chip (see CELL_* above)."""
    if "cell_m" not in _OFFS:
        g = torch.Generator(device="cpu")
        g.manual_seed(CELL_SEED)
        z = torch.randn(2, OFFSET_BANKS, 16, 16, generator=g, dtype=torch.float64)
        m = (CELL_DS + CELL_SIGMA * z[0]) * (CELL_DS + CELL_SIGMA * z[1]) / CELL_DS ** 2
        rm = m.mean(-1)
        LOG.warning("pa_noise: cell leakage multipliers: mean %.3f sd %.3f; row means: sd %.3f, %.1f%% positive, "
                    "min %.3f max %.3f", m.mean().item(), m.std().item(), rm.std().item(),
                    100.0 * (rm > 0).double().mean().item(), rm.min().item(), rm.max().item())
        if CELL_CAL != "none":
            ref = rm[..., None] if CELL_CAL == "row" else m.mean()
            m = m - (1.0 - CELL_CALRES) * ref
            LOG.warning("pa_noise: cell calibration %s res %.3f: residual multipliers mean %.4f sd %.4f; "
                        "row means sd %.4f", CELL_CAL, CELL_CALRES, m.mean().item(), m.std().item(),
                        m.mean(-1).std().item())
        _OFFS["cell_m"] = m.float().to(device)
    return _OFFS["cell_m"]


def _cell_groups(layer, n, device):
    """Output columns grouped by physical (bank, row): [(bank or None, row, index tensor)], cached per layer."""
    groups = getattr(layer, "_pa_cell_groups", None)
    if groups is not None:
        return groups
    p = torch.arange(n)
    if CELL_REMAP:
        name = getattr(layer, "prefix", "") or ""
        mm = re.search(r"layers\.(\d+)\.\w+\.(\w+)$", name)
        if not mm or mm.group(2) not in GROUP_OF:
            raise RuntimeError(f"pa_noise: no matrix index for layer {name!r}")
        g = torch.Generator(device="cpu")
        g.manual_seed(CELL_SEED + 7919 * (1 + 4 * int(mm.group(1)) + list(GROUP_OF).index(mm.group(2))))
        p = torch.randperm(n, generator=g)
    rows = p % 16
    groups = []
    if CELL_MAP == "interleave":
        for r in range(16):
            sel = (rows == r).nonzero().flatten()
            if len(sel):
                groups.append((None, r, sel.to(device)))
    else:
        banks = (p // 16) % OFFSET_BANKS
        for b in range(OFFSET_BANKS):
            for r in range(16):
                sel = ((banks == b) & (rows == r)).nonzero().flatten()
                if len(sel):
                    groups.append((b, r, sel.to(device)))
    layer._pa_cell_groups = groups
    return groups


def _blockmax(x, k):
    """absmax over consecutive blocks of k along the last dim, zero-padded to a multiple of k: [..., ceil(n / k)]."""
    pad = (-x.shape[-1]) % k
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    return x.abs().view(*x.shape[:-1], -1, k).amax(-1)


def _order_for(layer, n, device):
    """PA_NOISE_ORDER: the input-channel permutation of this projection (None: natural order), cached per layer."""
    if not ORDER_PATH:
        return None
    perm = getattr(layer, "_pa_perm", False)
    if perm is not False:
        return perm
    import numpy as np
    if "arrays" not in _ORDER:
        with np.load(ORDER_PATH) as z:
            if int(z["tile"]) != TILE:
                raise RuntimeError(f"pa_noise: order file {ORDER_PATH} is for tile {int(z['tile'])}, not {TILE}")
            _ORDER["arrays"] = {k: z[k] for k in z.files if k.startswith("L")}
    name = getattr(layer, "prefix", "") or ""
    m = re.search(r"layers\.(\d+)\.\w+\.(\w+)$", name)
    if not m or m.group(2) not in GROUP_OF:
        raise RuntimeError(f"pa_noise: no channel order for layer {name!r}")
    a = _ORDER["arrays"][f"L{int(m.group(1)):02d}_{GROUP_OF[m.group(2)]}"]
    if a.shape[0] != n:
        raise RuntimeError(f"pa_noise: order for {name!r} has {a.shape[0]} channels, layer has {n}")
    natural = bool(np.array_equal(a, np.arange(n)))
    perm = None if natural else torch.as_tensor(a, dtype=torch.long, device=device)
    layer._pa_perm = perm
    _state["order_sorted" if perm is not None else "order_natural"] = \
        _state.get("order_sorted" if perm is not None else "order_natural", 0) + 1
    return perm


def _in_rot(x, chunk=1024, inplace=False):
    """PA_NOISE_PROJ_ROT: x [..., n] -> x R along the last dim, R = diag(s) blockdiag(H_b / sqrt(b)), b = min(1024, largest
    power of two dividing n), s fixed random signs (seed 1); done in pieces of `chunk` leading rows to bound memory.
    inplace=True overwrites x (only for a contiguous tensor the caller owns)."""
    n = x.shape[-1]
    b = min(1024, n & -n)
    key = ("in", n, str(x.device))
    r = _ROT.get(key)
    if r is None:
        h = torch.ones(1, 1)
        while h.shape[0] < b:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        g = torch.Generator().manual_seed(1)
        s = torch.randint(0, 2, (n,), generator=g).float() * 2 - 1
        r = _ROT[key] = ((h / b ** 0.5).to(x.device), s.to(x.device), b)
    h, s, b = r
    flat = x.reshape(-1, n)
    out = flat if (inplace and x.is_contiguous()) else torch.empty_like(flat)
    for i in range(0, flat.shape[0], chunk):
        out[i:i + chunk] = ((flat[i:i + chunk] * s).view(-1, n // b, b) @ h).view(-1, n)
    return out.view(x.shape)


def _in_rot_t(x, chunk=1024):
    """Inverse of _in_rot (R is orthogonal): x [..., n] -> x R^T = (x blockdiag(H_b / sqrt(b))) diag(s), H_b symmetric;
    in pieces of `chunk` leading rows, into a new tensor."""
    n = x.shape[-1]
    key = ("in", n, str(x.device))
    if key not in _ROT:
        _in_rot(x.reshape(-1, n)[:1])                                   # builds the cached factors
    h, s, b = _ROT[key]
    flat = x.reshape(-1, n)
    out = torch.empty_like(flat)
    for i in range(0, flat.shape[0], chunk):
        out[i:i + chunk] = (flat[i:i + chunk].view(-1, n // b, b) @ h).view(-1, n) * s
    return out.view(x.shape)


def _dac_generator(device):
    if _state.get("dgen") is None:
        _state["dgen"] = torch.Generator(device=device)
        _state["dgen"].manual_seed(SEED + 7919)
    return _state["dgen"]


def _dac_proj(layer, x, sx, d, perm):
    """PA_NOISE_DAC_ENOB for a projection: output error [T, N] from the input DACs. x [T, K]: the encoded input (after
    the diagonal, the channel order and the rotation), sx [T, B]: its TILE-block absmax. The error dx of the encoded
    input is mapped back through the rotation, the order and the diagonal, so that the layer's own weight gives
    W dx_orig = (encoded tile weights) dx."""
    k = x.shape[1]
    dx = torch.empty_like(x).normal_(generator=_dac_generator(x.device))
    dx.mul_(sx.repeat_interleave(TILE, dim=1)[:, :k]).mul_(DAC_SIG)
    if PROJ_ROT:
        dx = _in_rot_t(dx)
    if perm is not None:
        y = torch.empty_like(dx)
        y[:, perm] = dx
        dx = y
    if d is not None:
        dx.mul_(d[None, :])
    w = layer.weight
    return torch.nn.functional.linear(dx.to(w.dtype), w).float()


def _tdiag_due(cls, lid):
    """PA_NOISE_TADC_DIAG: count this call (every TDIAG_EVERY-th call of each class and layer)?"""
    if not TDIAG_PATH:
        return False
    calls = _TD.setdefault("calls", {})
    k = f"{cls}|{lid}"
    c = calls.get(k, 0)
    calls[k] = c + 1
    return c % TDIAG_EVERY == 0


def _tdiag_slot(cls, lid, device):
    k = f"{cls}|{lid}"
    st = _TD["stats"].get(k)
    if st is None:
        z = lambda dt=torch.int64: torch.zeros((), dtype=dt, device=device)  # noqa: E731
        st = _TD["stats"][k] = {"cnt": torch.zeros(len(TDIAG_THR), dtype=torch.int64, device=device), "n": z(),
                                "max": z(torch.float32), "clip": z(), "adc_reads": z(), "sq": z(torch.float64)}
    return st


def _tdiag_count(st, a, n):
    """a: |P| of the reads (entries that are not real reads must be 0), n: number of real reads (int or 0-dim tensor).
    One pass over a for the lowest threshold; the higher ones on the few reads above it. 12-08: also the sum of P^2
    (mean-square read, product units, for the device note's ISI estimate); squares a in place (callers pass a temporary)."""
    m = a > TDIAG_THR[0]
    st["cnt"][0] += m.sum()
    t = a[m]
    for i, thr in enumerate(TDIAG_THR[1:], 1):
        st["cnt"][i] += (t > thr).sum()
    st["n"] += n
    st["max"] = torch.maximum(st["max"], a.max().float())
    del m, t
    st["sq"] += a.square_().sum(dtype=torch.float32).double()
    _tdiag_dump()


def _route_add(lk, rows, n2, n1, na, nb, device):
    """PV split counts by key length (buckets <=1k, <=2k, ... <=64k, >64k): query rows (x heads), keys with p > tau
    (two-pass rule), keys sent to the digital units by the rule in use, keys that one-pass rule A and rule B would send
    (0 when not computed)."""
    b = 0
    while b < 7 and lk > 1024 * 2 ** b:
        b += 1
    rt = _TD.setdefault("route", {})
    if b not in rt:
        rt[b] = torch.zeros(5, dtype=torch.int64, device=device)
    rt[b][0] += rows
    rt[b][1] += n2
    rt[b][2] += n1
    rt[b][3] += na
    rt[b][4] += nb


def _tdiag_dump(force=False):
    now = time.time()
    if not TDIAG_PATH or (not force and now - _TD["last"] < 30):
        return
    _TD["last"] = now
    out = {"tile": TILE, "tadc": TADC_RAW or "-", "enob": TADC_ENOB, "bits": TADC_BITS, "sigma_n": SIGMA_N_RAW,
           "attn_sigma": ATTN_SIGMA_RAW or "=sigma_n", "wq": WQ_RAW or "0", "cell48": CELL48_RAW, "rowoff48": ROWOFF48_RAW,
           "banks48": BANKS48, "static_seed": STATIC_SEED, "every": TDIAG_EVERY, "pv_tau": PV_TAU,
           "onepass": int(PV_ONEPASS), "thresholds": list(TDIAG_THR), "time": now,
           "stats": {k: {"cnt": st["cnt"].tolist(), "n": int(st["n"]), "max": float(st["max"]), "clip": int(st["clip"]),
                         "adc_reads": int(st["adc_reads"]), "sq": float(st["sq"])} for k, st in _TD["stats"].items()},
           "route_buckets": ["<=1k", "<=2k", "<=4k", "<=8k", "<=16k", "<=32k", "<=64k", ">64k"],
           "route_fields": ["rows x heads", "keys p>tau", "keys digital (rule in use)", "keys rule A", "keys rule B"],
           "route": {str(b): [int(v) for v in rt.tolist()] for b, rt in _TD.get("route", {}).items()}}
    path = f"{TDIAG_PATH}_{os.getpid()}.json"
    with open(path + ".tmp", "w") as f:
        json.dump(out, f)
    os.replace(path + ".tmp", path)


def _tlayer_info(layer):
    """(layer index, tile class qkv | o | gu | down, matrix index) of a projection, cached."""
    info = getattr(layer, "_pa_tinfo", None)
    if info is None:
        name = getattr(layer, "prefix", "") or ""
        m = re.search(r"layers\.(\d+)\.\w+\.(\w+)$", name)
        if not m or m.group(2) not in GROUP_OF:
            raise RuntimeError(f"pa_noise: no tile class for layer {name!r}")
        lid = int(m.group(1))
        info = layer._pa_tinfo = (lid, GROUP_OF[m.group(2)], 1 + 4 * lid + list(GROUP_OF).index(m.group(2)))
    return info


def _adc_params(cls, sig_a):
    """PA_NOISE_TADC: (r, LSB, lowest code, highest code, std of the Gaussian added before the quantizer) for class cls,
    or None. As adc_range.py: nominal TADC_BITS bits over +-r with two codes of headroom, extra Gaussian for the
    ENOB shortfall; sig_a = the analog noise of one read."""
    r = TADC_R.get(cls)
    if r is None:
        return None
    half = 2 ** (TADC_BITS - 1)
    ex2 = max((2.0 * r) ** 2 / 12.0 * (4.0 ** -TADC_ENOB - 4.0 ** -TADC_BITS), 0.0)
    return r, r * (1.0 + 2.0 / half) / half, -half, half - 1, math.sqrt(sig_a ** 2 + ex2)


def _static_maps(device):
    """Static error maps of the BANKS48 banks: G [banks, TILE rows, TILE columns] relative cell errors (x CELL48),
    O [banks, TILE rows] row offsets in product units (x ROWOFF48). Same random draws whatever the two sizes."""
    key = ("s48", str(device))
    if key not in _OFFS:
        g = torch.Generator(device="cpu")
        g.manual_seed(STATIC_SEED)
        G = torch.randn(BANKS48, TILE, TILE, generator=g) * CELL48
        O = torch.randn(BANKS48, TILE, generator=g) * ROWOFF48
        _OFFS[key] = (G.to(device), O.to(device))
    return _OFFS[key]


def _cell_vals(v, gmap):
    """Normalized values as the cells hold them: PA_NOISE_WQ rounding, then x (1 + G) (gmap: G at each value's cell,
    same shape as v, or None)."""
    if WQ_L:
        v = torch.round(v * WQ_L) / WQ_L
    if gmap is not None:
        v = v * (1.0 + gmap)
    return v


def _proj_banks(mi, r0, r1, nb, device):
    """Bank [R, nb] and cell row [R, 1] of the tiles holding weight rows r0:r1 (tile (row block, column block) of matrix
    mi goes to bank (7919 mi + row block * nb + column block) mod BANKS48)."""
    j = torch.arange(r0, r1, device=device)
    bank = (mi * 7919 + (j // TILE)[:, None] * nb + torch.arange(nb, device=device)[None, :]) % BANKS48
    return bank, (j % TILE)[:, None]


def _wenc_chunk(layer, d, perm, r0, r1, nb, pad):
    """Weight rows r0:r1 as the cells hold them before static errors: encoded (diagonal, channel order, rotation), in nb
    TILE-blocks, normalized per tile row: (w_hat [R, nb, TILE] float32, s_w [R, nb])."""
    wr = layer.weight[r0:r1].to(torch.float32, copy=True)
    if d is not None:
        wr = wr * d[None, :]
    if perm is not None:
        wr = wr[:, perm]
    if PROJ_ROT:
        wr = _in_rot(wr, inplace=True)
    if pad:
        wr = torch.nn.functional.pad(wr, (0, pad))
    wb = wr.view(r1 - r0, nb, TILE)
    sw = wb.abs().amax(-1)
    return wb / sw.clamp_min(1e-30)[..., None], sw


def _tsim_proj(layer, x_in):
    """PA_NOISE_TADC / WQ / CELL48 / ROWOFF48 / TADC_DIAG for one projection call. x_in [T, K]: the rows on the optics.
    Returns (error [T, N] float32 or None, adc): the static errors and, if this class has an ADC (adc True), the analog
    noise, clipping and quantization of every read; then the caller drops the aggregate Gaussian."""
    lid, cls, mi = _tlayer_info(layer)
    dev = x_in.device
    adc = _adc_params(cls, SIGMA_N)
    due = _tdiag_due(cls, lid)
    if adc is None and not STATIC48 and not due:
        return None, False
    w = layer.weight
    n, k = w.shape
    d = getattr(layer, "_pa_diag", False)
    if d is False:
        d = layer._pa_diag = _diag_for(layer, w.device)
    perm = _order_for(layer, k, w.device)
    x = x_in.float()
    if d is not None:
        x = x / d[None, :]
    if perm is not None:
        x = x[:, perm]
    if PROJ_ROT:
        x = _in_rot(x, inplace=(x.data_ptr() != x_in.data_ptr()))
    T = x.shape[0]
    nb = -(-k // TILE)
    pad = nb * TILE - k
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    xb = x.reshape(T, nb, TILE)
    sx = xb.abs().amax(-1)                                                    # [T, nb] input tile scales
    e = torch.zeros(T, n, dtype=torch.float32, device=dev) if (adc is not None or STATIC48) else None
    G, O = _static_maps(dev) if STATIC48 else (None, None)
    if adc is None and STATIC48:          # static errors only: exact, as GEMMs on the error of the stored values
        xr = x.to(torch.bfloat16)
        for r0 in range(0, n, 2048):
            r1 = min(n, r0 + 2048)
            wn, sw = _wenc_chunk(layer, d, perm, r0, r1, nb, pad)
            bank, row = _proj_banks(mi, r0, r1, nb, dev)
            if WQ_L or CELL48 > 0:
                dv = (_cell_vals(wn, G[bank, row] if CELL48 > 0 else None) - wn).mul_(sw[..., None])
                e[:, r0:r1] = (xr @ dv.view(r1 - r0, -1).to(torch.bfloat16).t()).float()
                del dv
            if ROWOFF48 > 0:
                e[:, r0:r1] += sx @ (O[bank, row] * sw).t()
            del wn, sw
        del xr
    if adc is None and not due:
        return e, False
    xh = (xb / sx.clamp_min(1e-30)[..., None]).to(torch.float16).transpose(0, 1).contiguous()   # [nb, T, TILE]
    del x, xb
    rc = max(1, min(n, int(TADC_MEM_GB * 2 ** 30 / (16 * nb * T))))
    gen = _generator(dev) if adc is not None else None
    st = _tdiag_slot(cls, lid, dev) if due else None
    for r0 in range(0, n, rc):
        r1 = min(n, r0 + rc)
        wn, sw = _wenc_chunk(layer, d, perm, r0, r1, nb, pad)
        P = torch.bmm(xh, wn.to(torch.float16).permute(1, 2, 0))             # [nb, T, R] exact sum of every read
        if st is not None:
            _tdiag_count(st, P.abs(), P.numel())
        if adc is None:
            del P, wn, sw
            continue
        r, lsb, lo, hi, sig = adc
        y = P.float()
        if STATIC48:
            bank, row = _proj_banks(mi, r0, r1, nb, dev)
            if WQ_L or CELL48 > 0:
                dv = _cell_vals(wn, G[bank, row] if CELL48 > 0 else None) - wn
                y += torch.bmm(xh, dv.to(torch.float16).permute(1, 2, 0))
                del dv
            if ROWOFF48 > 0:
                y += O[bank, row].t()[:, None, :]
        y += torch.empty_like(y).normal_(0.0, sig, generator=gen)
        y.mul_(1.0 / lsb).round_()
        if st is not None:
            st["clip"] += (y < lo).sum() + (y > hi).sum()
            st["adc_reads"] += y.numel()
        y.clamp_(lo, hi).mul_(lsb).sub_(P)
        y.mul_(sx.t()[:, :, None]).mul_(sw.t()[:, None, :])
        e[:, r0:r1] = y.sum(0)
        del y, P, wn, sw
    return e, adc is not None


def _tile_terms(layer, x_in):
    """Tile model terms for decode outputs [T, N]: var = sum_b s_x[t,b]^2 s_w[j,b]^2 (random part, units of sigma_n^2)
    and, with PA_NOISE_OFFSET, the deterministic offset error sum_b c[bank(b), j mod 16] s_w[j,b] s_x[t,b]. s_x: the
    token's 16-input tile absmax, s_w: the row's 16-weight tile absmax (after the optional power-of-two diagonal),
    the optics' encoding scales; the weight scales are cached per layer."""
    d = getattr(layer, "_pa_diag", False)
    if d is False:
        d = _diag_for(layer, layer.weight.device)
        layer._pa_diag = d
    perm = _order_for(layer, layer.weight.shape[1], layer.weight.device)
    sw = getattr(layer, "_pa_sw", None)
    if sw is None and LOWMEM:
        n, k = layer.weight.shape
        a = torch.empty(n, -(-k // TILE), dtype=torch.float32, device=layer.weight.device)
        rs = 1024 if PROJ_ROT else 4096
        for r0 in range(0, n, rs):
            blk = layer.weight[r0:r0 + rs].float()
            if d is not None:
                blk = blk * d[None, :]
            if perm is not None:
                blk = blk[:, perm]
            if PROJ_ROT:                                                   # blk is a fresh fp32 copy
                blk = _in_rot(blk, inplace=True)
            a[r0:r0 + rs] = _blockmax(blk, TILE)
            del blk
        layer._pa_sw = sw = a.t().contiguous().to(torch.bfloat16)        # [B, N]
        del a
    if sw is None:
        w = layer.weight.float()
        if d is not None:
            w = w * d[None, :]
        if perm is not None:
            w = w[:, perm]
        if PROJ_ROT:
            w = _in_rot(w)
        a = _blockmax(w, TILE).t().contiguous()                               # [B, N]
        layer._pa_sw = sw = a.to(torch.bfloat16)
        layer._pa_sw2 = a.pow(2).to(torch.bfloat16)
        del w, a
    x = x_in.float()
    if d is not None:
        x = x / d[None, :]
    if perm is not None:
        x = x[:, perm]
    if PROJ_ROT:                                       # in place only if x is not the caller's tensor
        x = _in_rot(x, inplace=(x.data_ptr() != x_in.data_ptr()))
    sx = _blockmax(x, TILE)                                                   # [T, B]
    sw2 = sw.float().pow(2).to(torch.bfloat16) if LOWMEM else layer._pa_sw2
    var = (sx.pow(2).to(torch.bfloat16) @ sw2).float()
    det = None
    if OFFSET_MODE == "energy" and OFFSET_BETA != 0:
        xu = x.view(x.shape[0], -1, 16) / sx.clamp_min(1e-30)[..., None]
        ex = xu.pow(2).mean(-1)                                                # [T, B] tile input energy
        det = ((ex * sx).to(torch.bfloat16) @ sw).float() * OFFSET_BETA
    if OFFSET_MODE == "cell" and OFFSET_BETA != 0:
        xu2 = (x.view(x.shape[0], -1, 16) / sx.clamp_min(1e-30)[..., None]).pow(2)   # [T, B, 16] input power
        m = _cell_m(x.device)                                                       # [banks, 16 rows, 16 cols]
        groups = _cell_groups(layer, sw.shape[1], x.device)
        det = torch.zeros_like(var)
        if CELL_MAP == "interleave":                                                # K-tile b on bank b % banks
            mb = m[torch.arange(xu2.shape[1], device=x.device) % m.shape[0]]          # [B, 16, 16]
            e_all = torch.einsum("tbi,bri->tbr", xu2, mb)                           # [T, B, 16]
            for _, r, idx in groups:
                det[:, idx] = ((e_all[:, :, r] * sx / 16).to(torch.bfloat16) @ sw[:, idx]).float()
            del e_all
        elif CELL_FAST and x.shape[0] <= 256:                                      # rowblock, decode-sized call
            mcol = getattr(layer, "_pa_cell_mcol", None)
            if mcol is None:                                                     # m[bank(j), row(j), :] as [16, N]
                mcol = torch.empty(16, sw.shape[1], device=x.device)
                for gb, r, idx in groups:
                    mcol[:, idx] = m[gb, r][:, None]
                layer._pa_cell_mcol = mcol
            xs = (xu2 * (sx / 16)[..., None]).to(torch.bfloat16)                 # [T, B, 16]
            for i0 in range(0, 16, 4):
                pi = torch.matmul(xs[:, :, i0:i0 + 4].permute(2, 0, 1), sw)      # [4, T, N]
                for k in range(pi.shape[0]):
                    det += pi[k].float() * mcol[i0 + k]
                del pi
            del xs
        else:
            for b in range(m.shape[0]):
                eb = xu2 @ m[b].t()                                                  # [T, B, 16 rows]
                for gb, r, idx in groups:
                    if gb == b:
                        det[:, idx] = ((eb[:, :, r] * sx / 16).to(torch.bfloat16) @ sw[:, idx]).float()
                del eb
        det *= OFFSET_BETA
    if OFFSET > 0:
        c = _offsets(x.device, layer)
        rows = torch.arange(sw.shape[1], device=x.device) % 16
        det = torch.zeros_like(var)
        for bank in range(OFFSET_BANKS):
            det += (sx[:, bank::OFFSET_BANKS].to(torch.bfloat16) @ sw[bank::OFFSET_BANKS]).float() * c[bank, rows][None, :]
    if DAC_ENOB > 0:
        e = _dac_proj(layer, x, sx, d, perm)
        if _state["calls"] % 4000 == 1:                                         # diagnostics: DAC vs analog noise
            _state["dac_e2"] = _state.get("dac_e2", 0.0) + float(e[:8].pow(2).sum())
            _state["dac_a2"] = _state.get("dac_a2", 0.0) + float(var[:8].sum()) * SIGMA_N ** 2
            LOG.warning("pa_noise: dac enob=%s calls=%d projection dac/analog rms (running)=%.4f", DAC_RAW,
                        _state["calls"], (_state["dac_e2"] / max(_state["dac_a2"], 1e-30)) ** 0.5)
        det = e if det is None else det + e
    return var, det


def _perturb(layer, out, x_in=None):
    if not ACTIVE or out.dim() != 2 or not _selected(layer):
        return out
    mask = _decode_mask(out.shape[0], out.device)
    if SCOPE == "prefill" and mask is not None:        # context-only ablation: noise on prefill tokens, exact decode
        mask = ~mask
    if POS_KIND and mask is not None:                  # position filter (PA_NOISE_POS); None = no metadata: exact
        pm = _pos_mask(out.shape[0], out.device)
        mask = None if pm is None else mask & pm
    _state["calls"] += 1
    _state["tok"] += out.shape[0]
    mst = None                                         # (any, all, count) of mask without a host sync (SCOPE=all)
    if SCOPE == "all" and mask is not None:
        mst = _state["pstats"] if POS_KIND else (out.shape[0] > 0, True, out.shape[0])
    if mask is None or not (mst[0] if mst is not None else bool(mask.any())):
        return out
    _state["adc_dithered"] = False
    if ADC_RAW:                                        # per-product readout quantization (PA_NOISE_ADC; includes OPTQ)
        out = _adcq(layer, out, x_in, mask)
    elif OPTQ_RAW:                                     # optics operand quantization (PA_NOISE_OPTQ), before the noise
        out = _optq(layer, out, x_in, mask)
    if SELROWS and not (mst[1] if mst is not None else bool(mask.all())):   # mixed batch: model only the decode rows
        sel = mask.nonzero().flatten()
        res = out.clone()
        res[sel] = _perturb_core(layer, out[sel], None if x_in is None else x_in[sel],
                                 torch.ones(sel.numel(), dtype=torch.bool, device=out.device))
        return res
    return _perturb_core(layer, out, x_in, mask, None if mst is None else mst[2])


def _perturb_core(layer, out, x_in, mask, msum=None):
    x = out.float()
    sizes = getattr(layer, "output_partition_sizes", None) or [x.shape[1]]
    if sum(sizes) != x.shape[1]:
        sizes = [x.shape[1]]
    noise = torch.empty_like(x)
    noise.normal_(generator=_generator(x.device))
    tile = NOISE_MODEL == "tile"
    if tile:
        var, det = _tile_terms(layer, x_in)
        e48, adc48 = None, False
        if TSIM and x_in is not None:                   # explicit TILE x TILE model (PA_NOISE_TADC / WQ / CELL48 / ...)
            if bool(mask.all()):
                e48, adc48 = _tsim_proj(layer, x_in)
            else:
                sel = mask.nonzero().flatten()
                if sel.numel():
                    es, adc48 = _tsim_proj(layer, x_in[sel])
                    if es is not None:
                        e48 = torch.zeros_like(x)
                        e48[sel] = es
        if _state.get("adc_dithered") or adc48:         # random part already inside the ADC codes (_adcq / _tsim_proj)
            noise.zero_()
        else:
            noise *= SIGMA_N * var.clamp_min(0).sqrt()
        if det is not None:
            noise += det
        if e48 is not None:
            noise += e48
    start = 0
    for s in sizes:
        seg = x[:, start:start + s]
        rms = seg.pow(2).mean(dim=1, keepdim=True).sqrt()
        if not tile:
            noise[:, start:start + s] *= SIGMA * rms
        if ROW_FRAC < 1.0:  # leading rows computed on the GPU: exact
            noise[:, start:start + s - int(round(ROW_FRAC * s))] = 0
        start += s
    noise *= mask[:, None]
    _state["noised"] += int(mask.sum()) if msum is None else msum
    if _state["calls"] % 4000 == 1:
        sel = mask.nonzero().flatten()[:4]
        r = (noise[sel].pow(2).mean() / x[sel].pow(2).mean()).sqrt().item()
        _state["ratio_sum"] += r
        _state["ratio_n"] += 1
        LOG.warning("pa_noise: sigma=%.4f calls=%d tokens=%d noised=%d sample rel-RMS=%.4f layers on/off=%d/%d",
                    SIGMA, _state["calls"], _state["tok"], _state["noised"], r,
                    _state.get("layers_on", 0), _state.get("layers_off", 0))
    return (x + noise).to(out.dtype)


def _fp8(t, scale):
    """E4M3 round trip of float32 t with scale (scalar or broadcastable), saturating like vLLM."""
    return (t / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float() * scale


def _probe_dump(force=False):
    now = time.time()
    if not PROBE_OUT or (not force and now - _probe["last_dump"] < 30):
        return
    _probe["last_dump"] = now
    path = f"{PROBE_OUT}_{os.getpid()}.json"
    with open(path + ".tmp", "w") as f:
        json.dump({"every": PROBE_EVERY, "probes": _probe["n"], "mixed_batches": _probe.get("mixed", 0),
                   "hist_edges": HIST_EDGES, "stats": _probe["stats"]}, f)
    os.replace(path + ".tmp", path)


def _probe_fp8(layer, x, out):
    if out.dim() != 2 or x.dim() != 2:
        return
    name = getattr(layer, "prefix", "") or ""
    kind = name.rsplit(".", 1)[-1]
    w = getattr(layer, "weight", None)
    if kind not in SEG_NAMES or w is None or w.dim() != 2 or tuple(w.shape) != (out.shape[1], x.shape[1]):
        return
    mask = _decode_mask(out.shape[0], out.device)
    if mask is None or not bool(mask.any()):
        return
    layer._pa_probe_calls = getattr(layer, "_pa_probe_calls", 0) + 1
    if layer._pa_probe_calls % PROBE_EVERY:
        return
    m = re.search(r"layers\.(\d+)\.", name)
    lid = m.group(1) if m else "?"
    with torch.no_grad():
        sw = getattr(layer, "_pa_fp8_sw", None)
        if sw is None:
            sw = (torch.maximum(w.max(), -w.min()).float() / FP8_MAX).clamp(min=1e-12)
            layer._pa_fp8_sw = sw
        xd = x[mask].float()
        # whole batch incl. prefill tokens (what vLLM does), decode tokens only (a pure decode batch), per token
        sx_tensor = (torch.maximum(x.max(), -x.min()).float() / FP8_MAX).clamp(min=1e-12)
        sx_dec = (xd.abs().max() / FP8_MAX).clamp(min=1e-12)
        sx_token = (xd.abs().amax(dim=1, keepdim=True) / FP8_MAX).clamp(min=1e-12)
        xq = {"w8a8_tensor": _fp8(xd, sx_tensor), "w8a8_tensor_dec": _fp8(xd, sx_dec),
              "w8a8_token": _fp8(xd, sx_token)}
        _probe["mixed"] = _probe.get("mixed", 0) + int(int(mask.sum()) < x.shape[0])
        n_out = w.shape[0]
        ref = torch.empty(xd.shape[0], n_out, device=x.device)
        ys = {v: torch.empty_like(ref) for v in VARIANTS}
        for r0 in range(0, n_out, 4096):
            wc = w[r0:r0 + 4096].float()
            wq = _fp8(wc, sw)
            ref[:, r0:r0 + 4096] = xd @ wc.T
            ys["w8a16"][:, r0:r0 + 4096] = xd @ wq.T
            for v in xq:
                ys[v][:, r0:r0 + 4096] = xq[v] @ wq.T
            del wc, wq
        sizes = list(getattr(layer, "output_partition_sizes", None) or [n_out])
        segs = SEG_NAMES[kind]
        if sum(sizes) != n_out or len(sizes) != len(segs):
            sizes, segs = [n_out], (kind,)
        edges = torch.tensor(HIST_EDGES, device=x.device)
        start = 0
        for seg, s in zip(segs, sizes):
            rref = ref[:, start:start + s].pow(2).mean(dim=1).sqrt().clamp(min=1e-30)
            for v in VARIANTS:
                r = (ys[v][:, start:start + s] - ref[:, start:start + s]).pow(2).mean(dim=1).sqrt() / rref
                key = f"{v}|{seg}|{lid}"
                st = _probe["stats"].setdefault(key, {"n": 0, "sum_r2": 0.0, "max_r": 0.0,
                                                      "hist": [0] * (len(HIST_EDGES) + 1)})
                st["n"] += int(r.numel())
                st["sum_r2"] += float(r.pow(2).sum())
                st["max_r"] = max(st["max_r"], float(r.max()))
                idx = torch.bucketize(r, edges).tolist()
                for i in idx:
                    st["hist"][i] += 1
            start += s
    _probe["n"] += 1
    if _probe["n"] % 5000 == 1:
        agg = {}
        for key, st in _probe["stats"].items():
            v = key.split("|", 1)[0]
            a = agg.setdefault(v, [0, 0.0])
            a[0] += st["n"]
            a[1] += st["sum_r2"]
        LOG.warning("pa_probe: probes=%d " + " ".join(f"{v}={math.sqrt(a[1] / max(a[0], 1)):.4f}"
                                                      for v, a in agg.items()), _probe["n"])
    _probe_dump()


def _emulate_fp8(layer, original, x):
    w = getattr(layer, "weight", None)
    bias_inside = getattr(layer, "bias", None) is not None and not getattr(layer, "skip_bias_add", False)
    if (w is None or w.dim() != 2 or x.dim() != 2 or w.dtype not in (torch.bfloat16, torch.float16)
            or bias_inside):  # not a plain unquantized projection (Llama has none of these): leave exact
        _emu["skipped"] += 1
        return original(layer, x)
    if EMULATE.endswith("_block"):
        return _emulate_fp8_block(layer, original, x, w)
    with torch.no_grad():
        sw = getattr(layer, "_pa_emu_sw", None)
        if sw is None and PROJ_ROT:   # FP8 with the optics' input rotation: E4M3(W R / sw) from FP32 W R, two passes
            amax = torch.zeros((), dtype=torch.float32, device=w.device)
            for r0 in range(0, w.shape[0], 1024):
                amax = torch.maximum(amax, _in_rot(w[r0:r0 + 1024].float(), inplace=True).abs().max())
            sw = (amax / FP8_MAX).clamp(min=1e-12)
            for r0 in range(0, w.shape[0], 1024):
                blk = _in_rot(w[r0:r0 + 1024].float(), inplace=True)
                w[r0:r0 + 1024].copy_((blk / sw).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).to(w.dtype))
            layer._pa_emu_sw = sw
            _emu["layers"] += 1
        elif sw is None:
            sw = (torch.maximum(w.max(), -w.min()).float() / FP8_MAX).clamp(min=1e-12)
            for r0 in range(0, w.shape[0], 4096):
                blk = w[r0:r0 + 4096]
                blk.copy_((blk.float() / sw).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).to(w.dtype))
            layer._pa_emu_sw = sw
            _emu["layers"] += 1
        if EMULATE == "w8a16":
            xin = _in_rot(x.float(), inplace=x.dtype != torch.float32).to(x.dtype) if PROJ_ROT else x
            scale = sw
        else:
            xf = x.float()
            if PROJ_ROT:                                    # x R (in place only on the fresh FP32 copy)
                xf = _in_rot(xf, inplace=xf.data_ptr() != x.data_ptr())
            if EMULATE == "w8a8_token":
                sx = (xf.abs().amax(dim=1, keepdim=True) / FP8_MAX).clamp(min=1e-12)
            else:
                sx = (xf.abs().max() / FP8_MAX).clamp(min=1e-12)
            xin = (xf / sx).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).to(x.dtype)
            scale = sx * sw
    result = original(layer, xin)
    out = result[0] if isinstance(result, tuple) else result
    out = (out.float() * scale).to(out.dtype)
    _emu["calls"] += 1
    _emu["tokens"] += x.shape[0]
    if _emu["calls"] % 50000 == 1:
        LOG.warning("pa_emulate: mode=%s layers quantized=%d calls=%d tokens=%d skipped=%d",
                    EMULATE, _emu["layers"], _emu["calls"], _emu["tokens"], _emu["skipped"])
    return (out,) + tuple(result[1:]) if isinstance(result, tuple) else out


def _emulate_decode_rows(layer, out, x):
    """PA_FP8_DECODE: FP8 (per-tensor weight scale; w8a16 or w8a8_token activations) on the decode tokens, for the last
    DEC_ROW_FRAC share of each output segment's rows (the optics' rows); the other rows stay as they are."""
    mask = _decode_mask(x.shape[0], x.device)
    w = getattr(layer, "weight", None)
    bias_inside = getattr(layer, "bias", None) is not None and not getattr(layer, "skip_bias_add", False)
    if (mask is None or w is None or w.dim() != 2 or x.dim() != 2 or w.dtype not in (torch.bfloat16, torch.float16)
            or bias_inside):
        return out
    dec = mask.nonzero().flatten()
    if not dec.numel():
        return out
    rows = getattr(layer, "_pa_dec_rows", None)
    if rows is None or rows.device != x.device:
        sizes = getattr(layer, "output_partition_sizes", None) or [w.shape[0]]
        if sum(sizes) != w.shape[0]:
            sizes = [w.shape[0]]
        parts, start = [], 0
        for sz in sizes:
            k = int(round(DEC_ROW_FRAC * sz))
            parts.append(torch.arange(start + sz - k, start + sz, device=x.device))
            start += sz
        rows = torch.cat(parts)
        layer._pa_dec_rows = rows
    if not rows.numel():
        return out
    with torch.no_grad():
        sw = getattr(layer, "_pa_emu_sw", None)
        if sw is None:
            sw = (torch.maximum(w.max(), -w.min()).float() / FP8_MAX).clamp(min=1e-12)
            layer._pa_emu_sw = sw
            _emu["layers"] += 1
        xd = x[dec]
        if DEC_EMULATE == "w8a16":
            xin, scale = xd, sw
        else:
            xf = xd.float()
            sx = (xf.abs().amax(dim=1, keepdim=True) / FP8_MAX).clamp(min=1e-12)
            xin = (xf / sx).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).to(x.dtype)
            scale = sx * sw
        outd = out[dec]
        for r0 in range(0, rows.numel(), 8192):         # weight rows quantized on the fly
            rr = rows[r0:r0 + 8192]
            wq = (w[rr].float() / sw).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).to(w.dtype)
            outd[:, rr] = (torch.nn.functional.linear(xin, wq).float() * scale).to(out.dtype)
            del wq
        out[dec] = outd
    _emu["dcalls"] = _emu.get("dcalls", 0) + 1
    if _emu["dcalls"] % 20000 == 1:
        LOG.warning("pa_emulate_decode_rows: mode=%s row_frac=%s calls=%d", DEC_EMULATE, DEC_ROW_FRAC, _emu["dcalls"])
    return out


def _emulate_prefill(layer, original, x):
    """FP8 (EMULATE) on the prefill tokens, exact BF16 + the noise model on the decode tokens."""
    result = original(layer, x)
    out = result[0] if isinstance(result, tuple) else result
    out = _perturb(layer, out, x)                      # decode tokens only (SCOPE=decode)
    if DEC_EMULATE:                                    # FP8 on the decode tokens' optics rows (PA_FP8_DECODE)
        out = _emulate_decode_rows(layer, out, x)
    mask = _decode_mask(x.shape[0], x.device)
    w = getattr(layer, "weight", None)
    bias_inside = getattr(layer, "bias", None) is not None and not getattr(layer, "skip_bias_add", False)
    if (mask is None or w is None or w.dim() != 2 or x.dim() != 2 or w.dtype not in (torch.bfloat16, torch.float16)
            or bias_inside):
        _emu["skipped"] += 1
        return (out,) + tuple(result[1:]) if isinstance(result, tuple) else out
    pre = (~mask).nonzero().flatten()
    if pre.numel():
        with torch.no_grad():
            sw = getattr(layer, "_pa_emu_sw", None)
            if sw is None:
                sw = (torch.maximum(w.max(), -w.min()).float() / FP8_MAX).clamp(min=1e-12)
                layer._pa_emu_sw = sw
                _emu["layers"] += 1
            xp = x[pre]
            if EMULATE == "w8a16":
                xin, scale = xp, sw
            else:
                xf = xp.float()
                if EMULATE == "w8a8_token":
                    sx = (xf.abs().amax(dim=1, keepdim=True) / FP8_MAX).clamp(min=1e-12)
                else:
                    sx = (xf.abs().max() / FP8_MAX).clamp(min=1e-12)
                xin = (xf / sx).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).to(x.dtype)
                scale = sx * sw
            outp = torch.empty(pre.numel(), w.shape[0], dtype=out.dtype, device=out.device)
            for r0 in range(0, w.shape[0], 8192):           # weight quantized on the fly, row blocks
                wq = (w[r0:r0 + 8192].float() / sw).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).to(w.dtype)
                outp[:, r0:r0 + 8192] = (torch.nn.functional.linear(xin, wq).float() * scale).to(out.dtype)
                del wq
            out[pre] = outp
        _emu["calls"] += 1
        _emu["tokens"] += int(pre.numel())
        if _emu["calls"] % 20000 == 1:
            LOG.warning("pa_emulate_prefill: mode=%s layers=%d calls=%d prefill tokens=%d skipped=%d",
                        EMULATE, _emu["layers"], _emu["calls"], _emu["tokens"], _emu["skipped"])
    return (out,) + tuple(result[1:]) if isinstance(result, tuple) else out


def _emulate_fp8_block(layer, original, x, w, bs=128):
    """Fine-grained FP8 (Qwen3-FP8 / DeepSeek-V3 recipe): weight scale per bs x bs block, activation scale (w8a8_block)
    per token per bs channels; operands fake-quantized (dequantized, rounded to the compute dtype)."""
    n, k = w.shape
    if n % bs or k % bs:
        raise ValueError(f"block FP8 emulation needs dimensions divisible by {bs}: {tuple(w.shape)}")
    with torch.no_grad():
        if not getattr(layer, "_pa_emu_blk", False):
            for r0 in range(0, n, 4096):
                blk = w[r0:r0 + 4096].float()
                v = blk.view(blk.shape[0] // bs, bs, k // bs, bs)
                sc = (v.abs().amax(dim=(1, 3), keepdim=True) / FP8_MAX).clamp(min=1e-12)
                q = (v / sc).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float() * sc
                w[r0:r0 + 4096].copy_(q.view(blk.shape).to(w.dtype))
                del blk, v, sc, q
            layer._pa_emu_blk = True
            _emu["layers"] += 1
        if EMULATE == "w8a8_block":
            xf = x.float().view(x.shape[0], k // bs, bs)
            sx = (xf.abs().amax(dim=2, keepdim=True) / FP8_MAX).clamp(min=1e-12)
            x = ((xf / sx).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float() * sx).view(x.shape[0], k).to(x.dtype)
    result = original(layer, x)
    _emu["calls"] += 1
    _emu["tokens"] += x.shape[0]
    if _emu["calls"] % 50000 == 1:
        LOG.warning("pa_emulate: mode=%s layers quantized=%d calls=%d tokens=%d skipped=%d",
                    EMULATE, _emu["layers"], _emu["calls"], _emu["tokens"], _emu["skipped"])
    return result


def _emulate_decode(layer, original, x):
    """FP8 (EMULATE w8a16 / w8a8_token, per-tensor weight scale) on the decode tokens, exact BF16 on prefill tokens."""
    result = original(layer, x)
    out = result[0] if isinstance(result, tuple) else result
    mask = _decode_mask(x.shape[0], x.device)
    w = getattr(layer, "weight", None)
    bias_inside = getattr(layer, "bias", None) is not None and not getattr(layer, "skip_bias_add", False)
    if (mask is None or w is None or w.dim() != 2 or x.dim() != 2 or w.dtype not in (torch.bfloat16, torch.float16)
            or bias_inside):
        _emu["skipped"] += 1
        return result
    dec = mask.nonzero().flatten()
    if dec.numel():
        with torch.no_grad():
            sw = getattr(layer, "_pa_emu_sw", None)
            if sw is None:
                sw = (torch.maximum(w.max(), -w.min()).float() / FP8_MAX).clamp(min=1e-12)
                layer._pa_emu_sw = sw
                _emu["layers"] += 1
            xd = x[dec]
            if EMULATE == "w8a16":
                xin, scale = xd, sw
            else:
                xf = xd.float()
                sx = (xf.abs().amax(dim=1, keepdim=True) / FP8_MAX).clamp(min=1e-12)
                xin = (xf / sx).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).to(x.dtype)
                scale = sx * sw
            outd = torch.empty(dec.numel(), w.shape[0], dtype=out.dtype, device=out.device)
            for r0 in range(0, w.shape[0], 8192):           # weight quantized on the fly, row blocks
                wq = (w[r0:r0 + 8192].float() / sw).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).to(w.dtype)
                outd[:, r0:r0 + 8192] = (torch.nn.functional.linear(xin, wq).float() * scale).to(out.dtype)
                del wq
            out[dec] = outd
        _emu["calls"] += 1
        _emu["tokens"] += int(dec.numel())
        if _emu["calls"] % 20000 == 1:
            LOG.warning("pa_emulate_decode: mode=%s layers=%d calls=%d decode tokens=%d skipped=%d",
                        EMULATE, _emu["layers"], _emu["calls"], _emu["tokens"], _emu["skipped"])
    return (out,) + tuple(result[1:]) if isinstance(result, tuple) else out


def _acc(name, x, mask, scale=1.0):
    """Running sums of (scale * x)^2 for the attention diagnostics (first query chunk of each request), over the
    entries where mask [c, Lk] is true. One head [g, c, Lk] at a time, so only one head-sized temporary is live
    (12-05: masked_select over the whole chunk ran a 32B run out of memory). 12-08: the sums stay on the GPU (float64
    tensors in _state, read when the diagnostics are logged), so there is no host sync per head."""
    tot = 0.0
    for h in range(x.shape[0]):
        xh = x[h] * scale
        xh.pow_(2)
        if mask is not None:
            xh.mul_(mask)
        tot = tot + xh.sum().double()
        del xh
    if mask is not None and name.endswith("_n2"):
        _state[name[:2] + "_cnt"] = (_state.get(name[:2] + "_cnt", 0)
                                     + mask.sum() * (x[0].numel() // mask.numel()) * x.shape[0])
    _state[name] = _state.get(name, 0.0) + tot


def _qk_rot(n, device):
    """PA_NOISE_QK_ROT: orthonormal R = diag(s) H_n / sqrt(n), H_n Sylvester Hadamard, s fixed random signs (seed 0)."""
    key = (n, str(device))
    r = _ROT.get(key)
    if r is None:
        if n & (n - 1):
            raise RuntimeError(f"pa_noise: PA_NOISE_QK_ROT needs a power-of-two head size, got {n}")
        h = torch.ones(1, 1)
        while h.shape[0] < n:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        g = torch.Generator().manual_seed(0)
        s = torch.randint(0, 2, (n,), generator=g).float() * 2 - 1
        r = _ROT[key] = (s[:, None] * h / n ** 0.5).to(device)
    return r


def _attn_lid(lname):
    m = re.search(r"layers\.(\d+)\.", lname or "")
    return int(m.group(1)) if m else -1


def _tk_prep(Ke, lid):
    """QK^T cells of one request: rotated keys Ke [kvH, L, D] in TILE-dim blocks, one tile row per key, normalized per
    key and block: (k_hat [kvH, L, nbd, TILE], stored values or None, s_k [kvH, L, nbd], row offsets or None).
    Bank of the tile (key block, dim block) of kv head h: (7919 layer + 1 + 131 h + key block * nbd + dim block)."""
    kvH, L, D = Ke.shape
    nbd = -(-D // TILE)
    pad = nbd * TILE - D
    kb = (torch.nn.functional.pad(Ke, (0, pad)) if pad else Ke).reshape(kvH, L, nbd, TILE)
    sk = kb.abs().amax(-1)
    kh = kb / sk.clamp_min(1e-30)[..., None]
    kq = off = None
    if STATIC48:
        G, O = _static_maps(Ke.device)
        dev = Ke.device
        j = torch.arange(L, device=dev)
        bank = (lid * 7919 + 1 + torch.arange(kvH, device=dev)[:, None, None] * 131 + (j // TILE)[None, :, None] * nbd
                + torch.arange(nbd, device=dev)[None, None, :]) % BANKS48                       # [kvH, L, nbd]
        row = (j % TILE)[None, :, None]
        if WQ_L or CELL48 > 0:
            kq = _cell_vals(kh, G[bank, row] if CELL48 > 0 else None)
        if ROWOFF48 > 0:
            off = O[bank, row]
    return kh, kq, sk, off


def _tv_prep(V, lid):
    """PV cells of one request: values V [kvH, L, D] in TILE-key blocks (tile rows = head dims, columns = keys),
    normalized per key block and dim: (v_hat [kvH, nbk, TILE, D], stored values or None, s_v [kvH, nbk, D], row offsets
    [kvH, nbk, D] or None). Bank of the tile (key block, dim block): (7919 layer + 2 + 131 h + key block * nbd + dim block)."""
    kvH, L, D = V.shape
    nbk = -(-L // TILE)
    pad = nbk * TILE - L
    vb = (torch.nn.functional.pad(V, (0, 0, 0, pad)) if pad else V).reshape(kvH, nbk, TILE, D)
    sv = vb.abs().amax(2)
    vh = vb / sv.clamp_min(1e-30)[:, :, None, :]
    vq = off = None
    if STATIC48:
        G, O = _static_maps(V.device)
        dev = V.device
        nbd = -(-D // TILE)
        dd = torch.arange(D, device=dev)
        bank = (lid * 7919 + 2 + torch.arange(kvH, device=dev)[:, None, None] * 131
                + torch.arange(nbk, device=dev)[None, :, None] * nbd + (dd // TILE)[None, None, :]) % BANKS48   # [kvH, nbk, D]
        if WQ_L or CELL48 > 0:
            gm = G[bank[:, :, None, :], (dd % TILE)[None, None, None, :],
                   torch.arange(TILE, device=dev)[None, None, :, None]] if CELL48 > 0 else None       # G[bank, d row, key column]
            vq = _cell_vals(vh, gm)
        if ROWOFF48 > 0:
            off = O[bank, (dd % TILE)[None, None, :]]
    return vh, vq, sv, off


def _tsim_qk(qc, R, tq, Lk, valid, adc, st, gen):
    """QK^T reads of one query chunk (PA_NOISE_TADC / WQ / CELL48 / ROWOFF48 / TADC_DIAG): qc [kvH, g, c, D] raw queries,
    tq = _tk_prep of the request's keys, valid [c, Lk] causal keys. Returns the error of the raw logits [kvH, g, c, Lk]
    (None when only the diagnostics ran)."""
    kh, kq, sk, off = tq
    kvH, g, c, D = qc.shape
    nbd = kh.shape[2]
    pad = nbd * TILE - D
    qe = qc @ R if R is not None else qc
    qb = (torch.nn.functional.pad(qe, (0, pad)) if pad else qe).reshape(kvH, g, c, nbd, TILE)
    sq = qb.abs().amax(-1)                                                       # [kvH, g, c, nbd]
    qh = qb / sq.clamp_min(1e-30)[..., None]
    err = None
    if adc is not None or kq is not None or off is not None:
        err = torch.zeros(kvH, g, c, Lk, dtype=torch.float32, device=qc.device)
    vm = valid[None, None]                                                       # [1, 1, c, Lk]
    for b in range(nbd):
        khb = kh[:, None, :Lk, b, :].transpose(-1, -2)                           # [kvH, 1, TILE, Lk]
        P = torch.matmul(qh[..., b, :], khb)                                     # [kvH, g, c, Lk] exact reads
        if st is not None:
            _tdiag_count(st, P.abs().mul_(vm), vm.sum() * (kvH * g))
        if err is None:
            continue
        scale = sq[..., b, None] * sk[:, None, None, :Lk, b]                     # s_q s_k [kvH, g, c, Lk]
        dP = torch.matmul(qh[..., b, :], kq[:, None, :Lk, b, :].transpose(-1, -2) - khb) if kq is not None else None
        if adc is not None:
            r, lsb, lo, hi, sig = adc
            y = P.clone()
            if dP is not None:
                y += dP
            if off is not None:
                y += off[:, None, None, :Lk, b]
            y += torch.empty_like(y).normal_(0.0, sig, generator=gen)
            y.mul_(1.0 / lsb).round_()
            if st is not None:
                st["clip"] += (((y < lo) | (y > hi)) & vm).sum()
                st["adc_reads"] += vm.sum() * (kvH * g)
            y.clamp_(lo, hi).mul_(lsb).sub_(P).mul_(scale)
            err += y
            del y
        else:
            if dP is not None:
                err += dP.mul_(scale)
            if off is not None:
                err += off[:, None, None, :Lk, b] * scale
        del P, scale, dP
    return err


def _tsim_pv(p, tv, Lk, adc, st, gen):
    """PV reads of one query chunk: p [kvH, g, c, Lk] the probabilities on the tiles (the digital ones already zero),
    tv = _tv_prep of the request's values. Returns the output error [kvH, g, c, D] (None if only the diagnostics ran)."""
    vh, vq, sv, off = tv
    kvH, g, c, _ = p.shape
    D = vh.shape[-1]
    nbk = -(-Lk // TILE)
    pad = nbk * TILE - Lk
    pb = (torch.nn.functional.pad(p, (0, pad)) if pad else p).reshape(kvH, g * c, nbk, TILE)
    sp = pb.amax(-1)                                                             # [kvH, gc, nbk] (p >= 0)
    ph = (pb / sp.clamp_min(1e-30)[..., None]).transpose(1, 2)                   # [kvH, nbk, gc, TILE]
    vhb = vh[:, :nbk]                                                            # [kvH, nbk, TILE, D]
    P = torch.matmul(ph, vhb)                                                    # [kvH, nbk, gc, D] exact reads
    live = sp > 0                                                                # blocks with a read
    if st is not None:
        _tdiag_count(st, P.abs(), live.sum() * D)
    if adc is None and vq is None and off is None:
        return None
    spt = sp.transpose(1, 2)[..., None]                                          # [kvH, nbk, gc, 1]
    svb = sv[:, :nbk, None, :]                                                   # [kvH, nbk, 1, D]
    dP = torch.matmul(ph, vq[:, :nbk] - vhb) if vq is not None else None
    if adc is not None:
        r, lsb, lo, hi, sig = adc
        y = P.clone()
        if dP is not None:
            y += dP
        if off is not None:
            y += off[:, :nbk, None, :]
        y += torch.empty_like(y).normal_(0.0, sig, generator=gen)
        y.mul_(1.0 / lsb).round_()
        if st is not None:
            st["clip"] += (((y < lo) | (y > hi)) & live.transpose(1, 2)[..., None]).sum()
            st["adc_reads"] += live.sum() * D
        y.clamp_(lo, hi).mul_(lsb).sub_(P).mul_(spt).mul_(svb)
        err = y.sum(1)
        del y
    else:
        err = torch.zeros(kvH, g * c, D, dtype=torch.float32, device=p.device)
        if dP is not None:
            err += dP.mul_(spt).mul_(svb).sum(1)
        if off is not None:
            err += (spt * svb * off[:, :nbk, None, :]).sum(1)
    return err.view(kvH, g, c, D)


def _route_add_many(lks, rows, counts, device):
    """_route_add for the decode rows of several requests: lks their key lengths, rows query rows x heads of each,
    counts [len(lks)] keys with p > tau (two-pass rule, also the rule in use: no one-pass rules on this path)."""
    byb = {}
    for i, lk in enumerate(lks):
        b = 0
        while b < 7 and lk > 1024 * 2 ** b:
            b += 1
        byb.setdefault(b, []).append(i)
    rt = _TD.setdefault("route", {})
    for b, idx in byb.items():
        if b not in rt:
            rt[b] = torch.zeros(5, dtype=torch.int64, device=device)
        c = counts.sum() if len(idx) == len(lks) else counts[torch.tensor(idx, device=device)].sum()
        rt[b][0] += rows * len(idx)
        rt[b][1] += c
        rt[b][2] += c


def _attn_decode_batch(impl, query, key, value, kv_cache, md, o_all, reqs, qsl, sl, gen):
    """PA_NOISE_ATTN for decode rows, batched (DECBATCH): requests reqs (indices into the batch, in order) have one query
    row each and keys 0..seq_len-1 (paged cache, the last one from this step's key/value rows). Same computation as the
    per-request loop of _attn_noise for the aggregate-Gaussian model: QK^T noise sigma_qk sqrt(sum_b s_q^2 s_k^2), exact
    FP32 softmax, PV split at PV_TAU, PV noise sigma_pv sqrt(sum_b s_p^2 s_v^2). Requests are taken in consecutive groups
    whose float32 key/value copies fit PA_NOISE_ATTN_MEM_GB; the random draws are made request by request in the loop's
    order (QK^T noise, then PV noise). One gather of the cache blocks per group; the query heads of a kv head are the
    rows of one GEMM (no broadcast copies of K and V). Block-table entries past a request's own blocks are replaced by its
    first block, and the values in its last key tile past its length are zeroed, so the PV tile scales and the PV
    product see only the request's keys; scores past its length are masked. Diagnostics stay on the GPU."""
    H, D, kvH = impl.num_heads, impl.head_size, impl.num_kv_heads
    g = H // kvH
    dev = query.device
    kvt = kv_cache.transpose(1, 2)                                            # [blocks, bsz, kvH, 2D], as _attn_noise
    bsz = kvt.shape[1]
    Rm = _qk_rot(D, dev) if QK_ROT else None
    nbd = -(-D // TILE)
    per_key = 20 * kvH * D + 24 * H                       # bytes per (request, key) of the group's live tensors
    budget = ATTN_MEM_GB * 2 ** 30
    i0 = 0
    while i0 < len(reqs):
        lmax, i1 = int(sl[reqs[i0]]), i0 + 1
        while i1 < len(reqs) and (i1 + 1 - i0) * max(lmax, int(sl[reqs[i1]])) * per_key <= budget:
            lmax, i1 = max(lmax, int(sl[reqs[i1]])), i1 + 1
        grp, i0 = reqs[i0:i1], i1
        m = len(grp)
        ls = [int(sl[r]) for r in grp]
        nb = [-(-x // bsz) for x in ls]
        nblk = max(nb)
        lg = nblk * bsz                                                        # gathered keys per request
        lt = -(-lg // TILE) * TILE                                            # V rows: whole key tiles
        ri = torch.tensor(grp, device=dev)
        bt = md.block_table[ri, :nblk].long()                                # [m, nblk]
        if min(nb) < nblk:                                                     # past a request's blocks: its block 0
            over = torch.arange(nblk, device=dev)[None, :] >= torch.tensor(nb, device=dev)[:, None]
            bt = torch.where(over, bt[:, :1], bt)
        gk = kvt[bt]                                                           # [m, nblk, bsz, kvH, 2D] bf16
        K = torch.empty(m, kvH, lg, D, dtype=torch.float32, device=dev)
        K.view(m, kvH, nblk, bsz, D).copy_(gk[..., :D].permute(0, 3, 1, 2, 4))
        V = torch.zeros(m, kvH, lt, D, dtype=torch.float32, device=dev)
        V[:, :, :lg].view(m, kvH, nblk, bsz, D).copy_(gk[..., D:].permute(0, 3, 1, 2, 4))
        del gk, bt
        qidx = torch.tensor([qsl[r] for r in grp], device=dev)
        ar = torch.arange(m, device=dev)
        last = torch.tensor([x - 1 for x in ls], device=dev)
        K[ar, :, last] = key[qidx].float()                                    # this step's rows, as in the loop
        V[ar, :, last] = value[qidx].float()
        tail = [(i, j) for i, x in enumerate(ls) for j in range(x, min(-(-x // TILE) * TILE, lt))]
        if tail:                                                               # last tile past the length: zero
            ti = torch.tensor(tail, device=dev)
            V[ti[:, 0], :, ti[:, 1]] = 0.0
            del ti
        kmask = torch.arange(lg, device=dev)[None, :] < torch.tensor(ls, device=dev)[:, None]       # [m, Lg]
        Ke = (K @ Rm) if QK_ROT else K.abs()
        if QK_ROT:
            Ke.abs_()
        sk2 = torch.stack([Ke[..., b * TILE:(b + 1) * TILE].amax(-1) for b in range(nbd)], -1).pow_(2)   # [m,kvH,Lg,Bd]
        del Ke
        Vt = V.view(m, kvH, lt // TILE, TILE, D)
        sv2 = torch.maximum(Vt.amax(-2), Vt.amin(-2).neg_()).pow_(2)         # [m, kvH, Bk, D]
        del Vt
        Q = query[qidx].float().view(m, kvH, g, D)
        s = torch.matmul(Q, K.transpose(-1, -2))                              # [m, kvH, g, Lg] raw q.k
        var = torch.matmul(_blockmax(Q @ Rm if QK_ROT else Q, TILE).pow(2), sk2.transpose(-1, -2))
        del sk2, Q, K
        vm = kmask[:, None, None, :]                                          # [m, 1, 1, Lg]
        nq = torch.zeros_like(s)
        npv = torch.empty(m, kvH, g, D, dtype=torch.float32, device=dev)
        for i, x in enumerate(ls):                                            # the loop's draws, in its order
            nq[i, :, :, :x] = torch.empty(kvH, g, x, dtype=torch.float32, device=dev).normal_(generator=gen)
            npv[i] = torch.empty(kvH, g, D, dtype=torch.float32, device=dev).normal_(generator=gen)
        nq.mul_(var.clamp_min_(0).sqrt_()).mul_(SIG_QK)
        del var
        nq.masked_fill_(~vm, 0.0)                                             # (keys past the length: not used)
        s.masked_fill_(~vm, 0.0)
        sc2 = float(impl.scale) ** 2
        _state["qk_n2"] = _state.get("qk_n2", 0.0) + nq.pow(2).sum().double() * sc2
        _state["qk_s2"] = _state.get("qk_s2", 0.0) + s.pow(2).sum().double() * sc2
        _state["qk_cnt"] = _state.get("qk_cnt", 0) + sum(ls) * g * kvH
        s.add_(nq)
        del nq
        s.mul_(impl.scale)
        s.masked_fill_(~vm, float("-inf"))
        p = torch.softmax(s, dim=-1)
        del s
        o = torch.matmul(p, V[:, :, :lg])                                     # [m, kvH, g, D]
        if PV_TAU > 0:                                                         # large p: digital, off the tiles
            big = p > PV_TAU
            nbig = big.sum(dim=(1, 2, 3))                                     # [m]
            _state["pv_dig"] = _state.get("pv_dig", 0) + nbig.sum()
            _state["pv_rows"] = _state.get("pv_rows", 0) + m * kvH * g
            _route_add_many(ls, kvH * g, nbig, dev)
            p.masked_fill_(big, 0.0)
            del big, nbig
        var = torch.matmul(_blockmax(p, TILE).pow(2), sv2)                    # [m, kvH, g, D]
        del p, sv2, V
        npv.mul_(var.clamp_min_(0).sqrt_()).mul_(SIG_PV)
        del var
        _state["pv_n2"] = _state.get("pv_n2", 0.0) + npv.pow(2).sum().double()
        _state["pv_s2"] = _state.get("pv_s2", 0.0) + o.pow(2).sum().double()
        o.add_(npv)
        o_all[qidx] = o.reshape(m, H, D).to(o_all.dtype)
        _state["attn_rows"] = _state.get("attn_rows", 0) + m
        del o, npv


def _attn_noise(impl, query, key, value, kv_cache, md, out, lname=""):
    """PA_NOISE_ATTN: recompute the attention of the optical rows with tile noise on QK^T and PV, overwriting `out`.

    Rows: every query row of a request with query length > 1 (SCOPE prefill; all requests with SCOPE all), minus the
    positions excluded by PA_NOISE_POS=from:K (those stay exact: on the GPU in mainline 1, on the engine's digital logic in
    mainline 2). Keys and values of positions 0..seq_len-1 come from the paged cache (context of earlier chunks) and from
    this step's key/value rows.
    Score noise (raw q.k, before the softmax scale): sigma_n * sqrt(sum_b s_q[i,b]^2 s_k[j,b]^2), b = head-dim blocks of
    TILE. PV noise: sigma_n * sqrt(sum_b s_p[i,b]^2 s_v[b,d]^2), b = key blocks of TILE (a tile holds TILE keys; future
    keys in a query's last tile have p = 0 but still set the tile's V scale). Softmax exact in FP32 (sidecar logic).
    12-08: with PA_NOISE_TADC (per class qk / pv) the noise of each read is drawn per tile and the reads are clipped and
    quantized (_tsim_qk, _tsim_pv) instead; PA_NOISE_WQ / CELL48 / ROWOFF48 add the static errors of the K and V cells;
    PA_NOISE_PV_ONEPASS uses the one-pass split rule (see the top)."""
    if getattr(md, "use_cascade", False):
        raise RuntimeError("pa_noise: PA_NOISE_ATTN does not handle cascade attention (disable prefix caching)")
    if not ATTN_DEC and getattr(md, "max_query_len", None) == 1:            # D2: decode rows only, all exact
        _state["attn_skip"] = _state.get("attn_skip", 0) + 1
        return
    nt = md.num_actual_tokens
    H, D, kvH = impl.num_heads, impl.head_size, impl.num_kv_heads
    g = H // kvH
    dev = query.device
    o_all = out[:nt].view(nt, H, D)
    key_cache, value_cache = kv_cache.transpose(1, 2).split(D, dim=-1)        # [blocks, block_size, kvH, D]
    bsz = key_cache.shape[1]
    qsl = md.query_start_loc.tolist()
    sl = md.seq_lens.tolist()
    gen = _generator(dev)
    dgen = _dac_generator(dev) if DAC_ENOB > 0 else None
    lid = _attn_lid(lname)
    adc_qk = _adc_params("qk", SIG_QK) if TADC_R else None
    adc_pv = _adc_params("pv", SIG_PV) if TADC_R else None
    st_qk = st_pv = None
    if TSIM:
        st_qk = _tdiag_slot("qk", lid, dev) if _tdiag_due("qk", lid) else None
        st_pv = _tdiag_slot("pv", lid, dev) if _tdiag_due("pv", lid) else None
    sim_qk = adc_qk is not None or STATIC48 or st_qk is not None
    sim_pv = adc_pv is not None or STATIC48 or st_pv is not None
    rules = PV_TAU > 0 and (PV_ONEPASS > 0 or bool(TDIAG_PATH))              # one-pass rules: applied or counted
    dec = []
    if DECBATCH and ATTN_DEC and SCOPE == "all" and not (sim_qk or sim_pv or DAC_QK or DAC_PV or rules):
        dec = [r for r in range(len(qsl) - 1) if qsl[r + 1] - qsl[r] == 1 and int(sl[r]) > 1
               and (POS_KIND != "from" or int(sl[r]) - 1 >= POS_K)]
        if dec:
            _attn_decode_batch(impl, query, key, value, kv_cache, md, o_all, dec, qsl, sl, gen)
    dec = set(dec)
    for r in range(len(qsl) - 1):
        if r in dec:
            continue
        q0, q1 = qsl[r], qsl[r + 1]
        n = q1 - q0
        if n == 0 or (n == 1 and (SCOPE != "all" or not ATTN_DEC)):
            continue
        L = int(sl[r])
        ctx = L - n
        start = max(0, POS_K - ctx) if POS_KIND == "from" else 0             # first optical row of this chunk
        if start >= n:
            continue
        if ctx > 0:
            blocks = md.block_table[r, :-(-ctx // bsz)].long()
            K = torch.cat([key_cache[blocks].reshape(-1, kvH, D)[:ctx], key[q0:q1]], 0)
            V = torch.cat([value_cache[blocks].reshape(-1, kvH, D)[:ctx], value[q0:q1]], 0)
        else:
            K, V = key[q0:q1], value[q0:q1]
        K = K.float().transpose(0, 1).contiguous()                             # [kvH, L, D]
        V = V.float().transpose(0, 1).contiguous()                             # [kvH, L, D]
        R = _qk_rot(D, dev) if QK_ROT else None                                # scales of the rotated q, k
        Ke = K @ R if QK_ROT else K
        sk2 = _blockmax(Ke, TILE).pow(2)                                       # [kvH, L, Bd]
        sv2 = _blockmax(V.transpose(1, 2), TILE).pow(2).transpose(1, 2)        # [kvH, Bk, D]
        tq = _tk_prep(Ke, lid) if sim_qk else None
        tv = _tv_prep(V, lid) if sim_pv else None
        del Ke
        Q = query[q0 + start:q1].float().view(-1, kvH, g, D).permute(1, 2, 0, 3)   # [kvH, g, nq, D]
        nq = Q.shape[2]
        row_f = 4 * H * L                                                     # 4 live [H, C, L] fp32 tensors per row
        if adc_qk is not None or STATIC48:                                     # + explicit QK^T reads (diagnostics
            row_f += 3 * H * L                                                 # alone keep the chunks, so the noise
        if adc_pv is not None or STATIC48:                                     # draws and outputs stay the same; their
            row_f += 3 * H * (-(-L // TILE)) * D                               # peak memory is then up to ~1.8x
        if PV_ONEPASS:                                                         # PA_NOISE_ATTN_MEM_GB)
            row_f += 3 * H * L                                                 # + logits kept for the one-pass rule
        C = max(1, int(ATTN_MEM_GB * 2 ** 30 / 4 / row_f))
        for c0 in range(0, nq, C):
            c1 = min(nq, c0 + C)
            qc = Q[:, :, c0:c1]
            pos = ctx + start + torch.arange(c0, c1, device=dev)
            Lk = ctx + start + c1                                              # causal: keys 0 .. last position
            s = torch.matmul(qc, K[:, None, :Lk].transpose(-1, -2))            # [kvH, g, c, Lk] raw q.k
            valid = torch.arange(Lk, device=dev)[None, :] <= pos[:, None]          # [c, Lk] causal keys
            eqk = _tsim_qk(qc, R, tq, Lk, valid, adc_qk, st_qk, gen) if tq is not None else None
            if adc_qk is None:
                var = torch.matmul(_blockmax(qc @ R if QK_ROT else qc, TILE).pow(2), sk2[:, None, :Lk].transpose(-1, -2))
                noise = torch.empty_like(s).normal_(generator=gen)
                noise.mul_(var.clamp_min_(0).sqrt_()).mul_(SIG_QK)
                if c0 == 0:                                                    # diagnostics: logit-scale RMS
                    _acc("qk_n2", noise, valid, impl.scale)
                    _acc("qk_s2", s, valid, impl.scale)
                s.add_(noise)
                del noise, var
            elif c0 == 0:                                                      # error of the explicit reads
                _acc("qk_n2", eqk, valid, impl.scale)
                _acc("qk_s2", s, valid, impl.scale)
            if eqk is not None:
                s.add_(eqk)
                del eqk
            if DAC_QK:                                                         # input DACs on q (K in the weight cells)
                qe = qc @ R if QK_ROT else qc
                dq = torch.empty_like(qe).normal_(generator=dgen)
                dq.mul_(_blockmax(qe, TILE).repeat_interleave(TILE, -1)[..., :D]).mul_(DAC_SIG)
                if QK_ROT:
                    dq = dq @ R.t()
                ds = torch.matmul(dq, K[:, None, :Lk].transpose(-1, -2))
                if c0 == 0:
                    _acc("qk_d2", ds, valid, impl.scale)
                s.add_(ds)
                del qe, dq, ds
            s.mul_(impl.scale)
            s.masked_fill_(~valid, float("-inf"))
            p = torch.softmax(s, dim=-1)
            if not rules:
                del s
            o = torch.matmul(p, V[:, None, :Lk])                               # [kvH, g, c, D]
            if PV_TAU > 0:                                                     # large p: digital, off the tiles
                big = p > PV_TAU
                if c0 == 0:
                    _state["pv_dig"] = _state.get("pv_dig", 0) + big.sum()
                    _state["pv_rows"] = _state.get("pv_rows", 0) + big.shape[0] * big.shape[1] * big.shape[2]
                n2 = big.sum()
                na = nb_ = 0
                if rules:                                                      # one-pass rules A and B (log domain)
                    nbk = -(-Lk // TILE)
                    padk = nbk * TILE - Lk
                    sb = (torch.nn.functional.pad(s, (0, padk), value=float("-inf")) if padk else s).view(kvH, g, -1, nbk, TILE)
                    del s
                    lt = math.log(PV_TAU)
                    mrun = torch.cummax(sb.amax(-1), dim=-1).values            # running max after each key block
                    ra = (sb - mrun[..., None]) > lt
                    del mrun
                    lrun = torch.logcumsumexp(torch.logsumexp(sb, -1), dim=-1)  # log of the running softmax sum
                    rb = (sb - lrun[..., None]) > lt
                    del lrun, sb
                    ra = ra.view(kvH, g, -1, nbk * TILE)[..., :Lk]
                    rb = rb.view(kvH, g, -1, nbk * TILE)[..., :Lk]
                    na, nb_ = ra.sum(), rb.sum()
                    if PV_ONEPASS:
                        big = (ra if PV_ONEPASS == 1 else rb) | big            # superset (guards against rounding)
                    del ra, rb
                _route_add(Lk, big.shape[0] * big.shape[1] * big.shape[2], n2, big.sum(), na, nb_, dev)
                p.masked_fill_(big, 0.0)
                if not DAC_PV:
                    del big
            dov = None
            if DAC_PV:                                                         # input DACs on the tile-encoded p
                dp = torch.empty_like(p).normal_(generator=dgen)
                dp.mul_(_blockmax(p, TILE).repeat_interleave(TILE, -1)[..., :Lk]).mul_(DAC_SIG)
                dp.mul_(valid)                                                 # keys after the query: not encoded
                if PV_TAU > 0:
                    dp.masked_fill_(big, 0.0)                                  # large p: digital, no DAC
                    del big
                dov = torch.matmul(dp, V[:, None, :Lk])
                del dp
            epv = _tsim_pv(p, tv, Lk, adc_pv, st_pv, gen) if tv is not None else None
            if adc_pv is None:
                var = torch.matmul(_blockmax(p, TILE).pow(2), sv2[:, None, :-(-Lk // TILE)])
                noise = torch.empty_like(o).normal_(generator=gen)
                noise.mul_(var.clamp_min_(0).sqrt_()).mul_(SIG_PV)
                if c0 == 0:
                    _acc("pv_n2", noise, None)
                    _acc("pv_s2", o, None)
                o.add_(noise)
                del noise, var
            elif c0 == 0:
                _acc("pv_n2", epv, None)
                _acc("pv_s2", o, None)
            del p
            if epv is not None:
                o.add_(epv)
                del epv
            if dov is not None:
                if c0 == 0:
                    _acc("pv_d2", dov, None)
                o.add_(dov)
                del dov
            o_all[q0 + start + c0:q0 + start + c1] = o.permute(2, 0, 1, 3).reshape(c1 - c0, H, D).to(o_all.dtype)
            _state["attn_rows"] = _state.get("attn_rows", 0) + (c1 - c0)
        del tq, tv
    _state["attn_calls"] = _state.get("attn_calls", 0) + 1
    if _state["attn_calls"] % 2000 == 1:
        a = {k: (float(v) if torch.is_tensor(v) else v) for k, v in _state.items()
             if k in ("qk_n2", "qk_s2", "pv_n2", "pv_s2", "qk_d2", "pv_d2", "qk_cnt", "pv_dig", "pv_rows",
                      "attn_rows", "attn_calls")}
        rq = (a.get("qk_n2", 0) / max(a.get("qk_s2", 0), 1e-30)) ** 0.5
        rp = (a.get("pv_n2", 0) / max(a.get("pv_s2", 0), 1e-30)) ** 0.5
        LOG.warning("pa_noise: attention noise calls=%d optical rows=%d tile=%d sigma_qk=%s sigma_pv=%s "
                    "logit noise rms=%.4f logit rms=%.4f (rel %.4f) pv rel noise rms=%.4f pv digital keys/row=%.3f",
                    a["attn_calls"], a.get("attn_rows", 0), TILE, SIG_QK, SIG_PV,
                    (a.get("qk_n2", 0) / max(a.get("qk_cnt", 1), 1)) ** 0.5,
                    (a.get("qk_s2", 0) / max(a.get("qk_cnt", 1), 1)) ** 0.5, rq, rp,
                    a.get("pv_dig", 0) / max(a.get("pv_rows", 0), 1))
        if PV_TAU > 0 and _TD.get("route"):
            tot = sum(v for v in _TD["route"].values())
            LOG.warning("pa_noise: pv split onepass=%d rows=%d keys/row p>tau=%.3f digital=%.3f rule A=%.3f rule B=%.3f",
                        PV_ONEPASS, int(tot[0]), *(float(tot[i]) / max(int(tot[0]), 1) for i in (1, 2, 3, 4)))
        if DAC_ENOB > 0:
            LOG.warning("pa_noise: attention dac enob=%s logit dac error rms (rel to logits)=%.4f pv dac error rel rms=%.4f",
                        DAC_RAW, (a.get("qk_d2", 0) / max(a.get("qk_s2", 0), 1e-30)) ** 0.5,
                        (a.get("pv_d2", 0) / max(a.get("pv_s2", 0), 1e-30)) ** 0.5)
    _tdiag_dump()


def _wrap_attn():
    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
    original = FlashAttentionImpl.forward
    if getattr(original, "_pa_noise", False):
        return

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output, *args, **kwargs):
        res = original(self, layer, query, key, value, kv_cache, attn_metadata, output, *args, **kwargs)
        if attn_metadata is not None and ACTIVE:
            _attn_noise(self, query, key, value, kv_cache, attn_metadata,
                        res if isinstance(res, torch.Tensor) else output, getattr(layer, "layer_name", ""))
        return res

    forward._pa_noise = True
    FlashAttentionImpl.forward = forward


def _wrap(cls):
    original = cls.forward
    if getattr(original, "_pa_noise", False):
        return

    def forward(self, input_):
        if EMULATE:
            if EMU_SCOPE == "prefill":
                return _emulate_prefill(self, original, input_)
            if EMU_SCOPE == "decode":
                return _emulate_decode(self, original, input_)
            return _emulate_fp8(self, original, input_)
        result = original(self, input_)
        if PROBE == "fp8":
            _probe_fp8(self, input_, result[0] if isinstance(result, tuple) else result)
            return result
        if not PROJ:
            return result
        if isinstance(result, tuple):
            return (_perturb(self, result[0], input_),) + tuple(result[1:])
        return _perturb(self, result, input_)

    forward._pa_noise = True
    cls.forward = forward


def _src_md5():
    import hashlib
    try:
        with open(__file__, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()
    except OSError:
        return "-"


def register():
    from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
    _wrap(ColumnParallelLinear)
    _wrap(RowParallelLinear)
    if ATTN:
        _wrap_attn()
    if not PROJ and not ATTN:
        raise RuntimeError("pa_noise: PA_NOISE_PROJ=0 only makes sense with PA_NOISE_ATTN=1")
    if ATTN_PARTS not in ("both", "qk", "pv"):
        raise RuntimeError(f"pa_noise: PA_NOISE_ATTN_PARTS={ATTN_PARTS!r} (both, qk or pv)")
    if (QK_ROT or PV_TAU > 0 or PV_ONEPASS) and not ATTN:
        raise RuntimeError("pa_noise: PA_NOISE_QK_ROT / PA_NOISE_PV_TAU / PA_NOISE_PV_ONEPASS need PA_NOISE_ATTN=1")
    if PROJ_ROT and EMULATE:
        if EMULATE not in ("w8a8_token", "w8a8_tensor", "w8a16") or EMU_SCOPE != "all" or DEC_EMULATE:
            raise RuntimeError("pa_noise: PA_NOISE_PROJ_ROT with PA_FP8_EMULATE needs w8a8_token, w8a8_tensor or w8a16 "
                               "with PA_FP8_EMULATE_SCOPE=all")
    elif PROJ_ROT and (NOISE_MODEL != "tile" or OFFSET > 0 or OFFSET_BETA != 0 or ADC_RAW or OPTQ_RAW):
        raise RuntimeError("pa_noise: PA_NOISE_PROJ_ROT is only implemented for the plain tile model")
    LOG.warning("pa_noise: v3 tile=%d order=%s attn=%d attn_mem_gb=%s attn_sigma=%s parts=%s proj=%d qkrot=%d "
                "pvtau=%s projrot=%d dac_enob=%s ", TILE, ORDER_PATH or "-", int(ATTN), ATTN_MEM_GB,
                ATTN_SIGMA_RAW or "=sigma_n", ATTN_PARTS, int(PROJ), int(QK_ROT), PV_TAU, int(PROJ_ROT), DAC_RAW or "0")
    LOG.warning("pa_noise: v3b tadc=%s enob=%s bits=%s mem=%s wq=%s cell48=%s rowoff48=%s banks=%d sseed=%d onepass=%d "
                "tdiag=%s every=%d attn_dec=%d decbatch=%d build=1209b src_md5=%s ", TADC_RAW or "-", TADC_ENOB,
                TADC_BITS, TADC_MEM_GB, WQ_RAW or "0", CELL48_RAW, ROWOFF48_RAW, BANKS48, STATIC_SEED, int(PV_ONEPASS),
                TDIAG_PATH or "-", TDIAG_EVERY, int(ATTN_DEC), int(DECBATCH), _src_md5())
    LOG.warning("pa_noise: registered, sigma=%s model=%s sigma_n=%s diag=%s scope=%s seed=%s row_frac=%s exclude=%s "
                "include=%s probe=%s/%d emulate=%s emuscope=%s offset=%s/%d offmode=%s beta=%s lowmem=%d cell=%s/%s/%d/%d cal=%s/%s fast=%d selrows=%d pid=%s pos=%s decemu=%s/%s optq=%s adc=%s adcdither=%d adcsub=%d", SIGMA, NOISE_MODEL, SIGMA_N_RAW, DIAG_PATH or "-", SCOPE, SEED,
                ROW_FRAC, EXCLUDE, INCLUDE, PROBE or "-", PROBE_EVERY,
                EMULATE or "-", EMU_SCOPE, OFFSET, OFFSET_BANKS, OFFSET_MODE, OFFSET_BETA_RAW, int(LOWMEM), CELL_SIGMA_RAW, CELL_MAP, int(CELL_REMAP), CELL_SEED, CELL_CAL, CELL_CALRES, int(CELL_FAST), int(SELROWS), os.getpid(), POS_RAW or "-", DEC_EMULATE or "-", DEC_ROW_FRAC, OPTQ_RAW or "-", ADC_RAW or "-", int(ADC_DITHER), int(ADC_SUBDITHER))
