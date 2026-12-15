"""CPU reference kernels for the reviewed, projected TFLN scenarios.

Only NumPy/SciPy are imported. This module does no hardware discovery, logging,
training, file I/O or experiment scheduling. A caller must use CpuSimulationRun
for a scientific run. Frequencies are Hz, times s, powers W and currents A.
The idealized half-FSR tuning and component combinations are assumptions.
"""
from dataclasses import asdict, dataclass, field, replace
import copy
import hashlib
import json
from functools import lru_cache

import numpy as np
from scipy import fft, signal, special

C0 = 299792458.0
Q = 1.602176634e-19
KB = 1.380649e-23


@dataclass(frozen=True)
class Noise:
    shot: bool = True
    thermal: bool = True
    rin: bool = True
    phase: bool = True
    tx_jitter: bool = True
    rx_jitter: bool = True

    @classmethod
    def off(cls):
        return cls(False, False, False, False, False, False)


@dataclass(frozen=True)
class SimConfig:
    rate_hz: float = 50e9
    sample_hz: float = 5*C0/366.945e-6
    eo_hz: float = 100e9
    pd_hz: float = 206e9
    rx_hz: float = 110e9
    vpi_v: float = 1.0
    input_er_db: float = 20.0
    weight_er_db: float = 40.0
    router_er_db: float = 40.0
    l16_weight_er_db: float | None = None  # None: same dynamic MZM as input
    amzi_delay_s: float = 366.945e-6 / C0
    wavelength_mode: str = "half_fsr_tuned"
    wavelength_plus_m: float = 1546.7e-9
    wavelength_minus_m: float = 1550.0e-9
    laser_power_w: float = 0.108  # each source, BEFORE TFLN input facet
    responsivity_a_w: float = 0.81278  # fiber-tip reference, PD coupling included
    dark_current_a: float = 116.224e-12
    load_ohm: float = 50.0
    temperature_k: float = 300.0
    rin_db_hz: float = -170.0
    rin_cutoff_hz: float = 1e12
    linewidth_hz: float = 82e3
    tx_jitter_s: float = 75e-15
    rx_jitter_s: float | None = None  # None: conservative record-length bins
    input_facet_db: float = 0.54
    output_facet_db: float = 0.54
    input_mzm_loss_db: float = 1.0
    l16_weight_mzm_loss_db: float = 1.0
    router_loss_db: float = 0.3
    weight_loss_db: float = 0.3
    splitter_excess_db: float = 4 * 0.054
    straight_loss_db: float = 0.0  # unknown length, explicit ideal omission
    extra_route_db: float = 0.0  # explicit ideal omission, NOT measured zero
    sample_phase: float = 0.5
    reference_delay_s: float | None = None  # declared DC group-delay alignment
    flight_delay_s: float = 0.0  # unknown absolute flight; zero is coordinate only
    l16_skew_s: float = 0.0
    warmup_s: float = 200e-12
    delay_taps: int = 33
    max_fine_samples: int = 20_000_000
    max_working_bytes: int = 12_000_000_000
    noise: Noise = field(default_factory=Noise)
    ase_enabled: bool = False  # reserved; requires separately reviewed EDFA plane
    router_static_balance: bool = True

    def __post_init__(self):
        positive = ("rate_hz", "sample_hz", "eo_hz", "pd_hz", "rx_hz", "vpi_v",
                    "amzi_delay_s", "laser_power_w", "responsivity_a_w",
                    "load_ohm", "temperature_k", "warmup_s", "rin_cutoff_hz")
        for name in positive:
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("input_er_db", "weight_er_db", "router_er_db"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.l16_weight_er_db is not None and self.l16_weight_er_db <= 0:
            raise ValueError("l16_weight_er_db must be positive")
        for name in ("dark_current_a", "linewidth_hz", "tx_jitter_s",
                     "input_facet_db", "output_facet_db", "input_mzm_loss_db",
                     "l16_weight_mzm_loss_db", "router_loss_db", "weight_loss_db",
                     "splitter_excess_db", "straight_loss_db", "extra_route_db"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative and finite")
        if self.rx_jitter_s is not None and self.rx_jitter_s < 0:
            raise ValueError("negative receiver jitter")
        if not 0 <= self.sample_phase < 1:
            raise ValueError("sample_phase must lie in [0, 1)")
        if self.sample_hz < 4e12 or self.rin_cutoff_hz >= self.sample_hz / 2:
            raise ValueError("Require Fs >=4 THz and RIN cutoff below Nyquist")
        if self.wavelength_mode not in {"half_fsr_tuned", "literal_reported"}:
            raise ValueError("unknown wavelength mode")
        if self.delay_taps < 9 or self.delay_taps % 2 != 1:
            raise ValueError("fractional delay needs an odd tap count >=9")
        if self.ase_enabled:
            raise NotImplementedError("EDFA ASE sensitivity requires explicit gain/NF/BPF and source sharing; no silent zero ASE")


@dataclass
class Calibration:
    scenario: str
    gain_a: np.ndarray
    offset_a: np.ndarray
    sample_phase: float
    global_anchor_gain_a: float
    pilot_seed: int
    pilot_count: int
    weights_sha256: str
    config_sha256: str
    phase_scores: dict
    sample_offset_s: float | None = None
    branch_coefficients: np.ndarray | None = None
    method: str = "legacy_affine"
    protocol: dict = field(default_factory=dict)


@dataclass
class SimResult:
    products: np.ndarray | None
    rows: np.ndarray
    ideal_products: np.ndarray | None
    ideal_rows: np.ndarray
    components: dict
    sample_time_s: np.ndarray
    traces: dict
    metadata: dict


def attenuation(db):
    """Power transmission, not a field amplitude."""
    return 10.0 ** (-np.asarray(db) / 10.0)


def array_hash(a):
    a = np.ascontiguousarray(a, dtype="<f8")
    return hashlib.sha256(str(a.shape).encode() + a.tobytes()).hexdigest()


def config_hash(config):
    # Sampling phase is selected by the calibration itself; noise ablations
    # may reuse its coefficients without claiming a different calibration.
    obj = asdict(config)
    for key in ("sample_phase", "noise", "sample_hz", "max_fine_samples",
                "max_working_bytes", "delay_taps", "reference_delay_s"):
        obj.pop(key)
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def carrier_frequencies(config):
    minus = C0 / config.wavelength_minus_m
    plus = C0 / config.wavelength_plus_m
    if config.wavelength_mode == "half_fsr_tuned":
        minus = plus - 1 / (2 * config.amzi_delay_s)
    center = (plus + minus) / 2
    return np.array([plus - center, minus - center]), np.array([plus, minus])


def rx_jitter_for_duration(duration_s):
    """Upward binning is a modeling rule, not an interpolated measured curve."""
    if duration_s < 1e-6:
        return 15e-15
    for duration, sigma in ((10e-6, 25e-15), (100e-6, 40e-15), (1e-3, 50e-15)):
        if duration_s <= duration:
            return sigma
    raise ValueError("RX jitter specification unknown for records longer than 1 ms")


def rx_response(frequency_hz, cutoff_hz=110e9):
    """Analog fourth-order Bessel, DC=1 and |H(cutoff)|=1/sqrt(2)."""
    _, poles, _ = signal.besselap(4, norm="mag")
    s = 1j * np.asarray(frequency_hz) / cutoff_hz
    out = np.ones_like(s, dtype=np.complex128)
    for pole in poles:
        out *= -pole / (s - pole)
    return out


def receiver_response(frequency_hz, config, *, include_pd=True):
    h = rx_response(frequency_hz, config.rx_hz)
    if include_pd:
        h = h / (1 + 1j * np.asarray(frequency_hz) / config.pd_hz)
    return h


def reference_delay(config, scenario):
    """DC group delay for label alignment; not an absolute flight prediction."""
    if config.reference_delay_s is not None:
        return config.reference_delay_s
    _, poles, _ = signal.besselap(4, norm="mag")
    rx_delay = float(np.real(np.sum(-1 / poles))) / (2 * np.pi * config.rx_hz)
    optical_delay = config.amzi_delay_s if scenario == "P256" else 0.0
    return 1/(2*np.pi*config.eo_hz) + 1/(2*np.pi*config.pd_hz) + rx_delay + optical_delay


def eo_voltage(commands_v, edges_s, times_s, bandwidth_hz, initial_v=None):
    """Exact first-order voltage at arbitrary times and jittered NRZ edges."""
    commands = np.asarray(commands_v, dtype=np.float64)
    edges = np.asarray(edges_s, dtype=np.float64)
    t = np.asarray(times_s, dtype=np.float64)
    if commands.ndim != 1 or commands.shape != edges.shape or len(edges) == 0:
        raise ValueError("one command per edge required")
    if np.any(np.diff(edges) <= 0):
        raise ValueError("jitter reordered edges")
    initial = commands[0] if initial_v is None else float(initial_v)
    k = 2*np.pi*bandwidth_hz
    states = np.empty_like(commands)
    states[0] = initial
    for n in range(1, len(edges)):
        states[n] = commands[n-1] + (states[n-1]-commands[n-1])*np.exp(-k*(edges[n]-edges[n-1]))
    idx = np.searchsorted(edges, t, side="right") - 1
    clipped = np.maximum(idx, 0)
    out = commands[clipped] + (states[clipped]-commands[clipped])*np.exp(-k*np.maximum(t-edges[clipped], 0))
    return np.where(idx < 0, initial, out)


def mzm_field(voltage_v, vpi_v=1.0, er_db=20.0, loss_db=0.0):
    """Push-pull arm imbalance; retains its complex finite-ER field phase."""
    root_r = 10**(-er_db/20)
    a, b = (1+root_r)/2, (1-root_r)/2
    psi = np.pi/2 - np.pi*np.asarray(voltage_v)/vpi_v
    return np.sqrt(attenuation(loss_db)) * (a*np.exp(.5j*psi) + b*np.exp(-.5j*psi))


def command_voltage(u, vpi_v):
    u = np.asarray(u, dtype=np.float64)
    if np.any(~np.isfinite(u)) or np.any((u < 0) | (u > 1)):
        raise ValueError("normalized rail commands must be within [0,1]")
    return vpi_v/np.pi * np.arcsin(2*u-1)


def delay_envelope(field, delay_s, sample_hz, carrier_hz=0.0, times_s=None, taps=33):
    """Windowed-sinc delay of slow envelope; exact carrier phase factor.

    Constant-envelope boundary extension is confined to record margins. The
    finite interpolation kernel is checked by 4/8-THz and tap refinement.
    """
    e = np.asarray(field, dtype=np.complex128)
    t = np.arange(len(e))/sample_hz if times_s is None else np.asarray(times_s)
    base = e*np.exp(-2j*np.pi*carrier_hz*t)
    shift = delay_s*sample_hz
    nearest = int(round(shift))
    if abs(shift-nearest) < 1e-9:
        if nearest >= 0:
            delayed = np.r_[np.full(nearest, base[0]), base][:len(base)]
        else:
            delayed = np.r_[base[-nearest:], np.full(-nearest, base[-1])]
        return delayed*np.exp(2j*np.pi*carrier_hz*(t-delay_s))
    integer = int(np.floor(shift))
    frac = shift-integer
    half = taps//2
    k = np.arange(-half, half+1)
    kernel = np.sinc(k-frac)*np.kaiser(taps, 8.6)
    kernel /= kernel.sum()
    pad = half+abs(integer)+2
    extended = np.pad(base, (pad, pad), mode="edge")
    interpolated = signal.fftconvolve(extended, kernel, mode="same")
    delayed = interpolated[pad-integer:pad-integer+len(e)]
    return delayed*np.exp(2j*np.pi*carrier_hz*(t-delay_s))


def coupler_kappa(er_db):
    """Two identical unitary couplers yield through-port ER=10^(ER/10)."""
    return (1-10**(-er_db/20))/2


def amzi_ports(e, delayed, phase, er_db=20.0, loss_db=0.0):
    """Two identical C=[[sqrt(1-k),i sqrt(k)],[i sqrt(k),sqrt(1-k)]].

    Returns cross and through ports. Their imbalance is physical: at finite
    ER the signed difference includes a residual common-intensity term.
    """
    k = coupler_kappa(er_db)
    scale = np.sqrt(attenuation(loss_db))
    term = np.exp(1j*phase)*delayed
    return scale*1j*np.sqrt(k*(1-k))*(e+term), scale*((1-k)*e-k*term)


def routing_ports(e1, e2, d1, d2, phase, er_db=20.0, loss_db=0.0):
    """Same two unitary couplers as the weight cell, with both inputs.

    Selected port is cross for input 1, through for input 2. A fixed source
    attenuation balances their desired-wavelength peaks, never adds power.
    """
    k = coupler_kappa(er_db)
    t, r = np.sqrt(1-k), np.sqrt(k)
    short = t*e1+1j*r*e2
    long = np.exp(1j*phase)*(1j*r*d1+t*d2)
    scale = np.sqrt(attenuation(loss_db))
    return scale*(1j*r*short+t*long), scale*(t*short+1j*r*long)


def intensity_basis(e, delayed):
    c = e*np.conjugate(delayed)
    return np.array([abs(e)**2, abs(delayed)**2, c.real, c.imag])


def port_coefficients(phase, er_db=20.0, loss_db=0.0):
    k = coupler_kappa(er_db)
    cross = 2*k*(1-k)*np.array([np.cos(phase), np.sin(phase)])
    scale = attenuation(loss_db)
    return scale*np.r_[k*(1-k), k*(1-k), cross], scale*np.r_[(1-k)**2, k*k, -cross]


class Receiver:
    """Zero-padded analog-frequency response, causal scored interior.

    Records include a warmup and trailing guard. No circularly wrapped samples
    are scored. The finite-band representation must pass sampling refinement.
    """
    def __init__(self, times_s, config):
        self.times = times_s
        self.config = config
        self.nfft = fft.next_fast_len(len(times_s)+int(np.ceil(config.warmup_s*config.sample_hz)))
        freq = fft.rfftfreq(self.nfft, 1/config.sample_hz)
        self.h_signal = receiver_response(freq, config)
        self.h_thermal = receiver_response(freq, config, include_pd=False)

    def filter(self, values, *, thermal=False):
        h = self.h_thermal if thermal else self.h_signal
        values = np.asarray(values, dtype=np.float64)
        return fft.irfft(fft.rfft(values, n=self.nfft)*h, n=self.nfft)[:len(values)]

    def sample(self, values, times):
        if np.min(times) < self.times[0] or np.max(times) > self.times[-1]:
            raise ValueError("sample outside simulated record")
        # Six-point local Lagrange interpolation avoids linear interpolation's
        # artificial attenuation of the residual ~408-GHz beat off the grid.
        position = (np.asarray(times)-self.times[0])*self.config.sample_hz
        index = np.floor(position).astype(np.int64)
        fraction = position-index
        if np.min(index) < 2 or np.max(index)+3 >= len(values):
            raise ValueError("sample lacks six-point interpolation margin")
        out = np.zeros_like(position, dtype=np.float64)
        for node in (-2, -1, 0, 1, 2, 3):
            weight = np.ones_like(fraction)
            for other in (-2, -1, 0, 1, 2, 3):
                if other != node:
                    weight *= (fraction-other)/(node-other)
            out += weight*np.asarray(values)[index+node]
        return out


def _rng(seed, *identity):
    return np.random.default_rng(np.random.SeedSequence([int(seed), *map(int, identity)]))


def normals_at(seed, identity, first_index, count):
    """Counter-indexed Gaussian grid: overlapping chunks have identical noise.

    Philox advances in four-uint64 blocks. Each uint64 maps to one strictly
    interior uniform and then an inverse-normal draw; no variable RNG cache.
    """
    start = int(first_index)+(1 << 48)
    if start < 0:
        raise ValueError("noise time index outside supported range")
    bitgen = np.random.Philox(np.random.SeedSequence([int(seed), *map(int, identity)]))
    block, offset = divmod(start, 4)
    bitgen.advance(block)
    raw = bitgen.random_raw(int(count)+offset)[offset:]
    uniform = ((raw >> 11).astype(np.float64)+.5)*(2.0**-53)
    return special.ndtri(uniform)


def _laser(times, config, seed, source, *, phase_irrelevant=False):
    n = len(times)
    amp = np.ones(n)
    if config.noise.rin:
        # Fixed physical 128-ps Kaiser window approximates the fixed 1-THz
        # brick-wall cutoff; Fs refinement changes taps, not physical cutoff.
        half = int(np.ceil(64e-12*config.sample_hz))
        kernel = signal.firwin(2*half+1, config.rin_cutoff_hz, fs=config.sample_hz, window=("kaiser", 8.6))
        start = int(round(times[0]*config.sample_hz))
        white = normals_at(seed, (10, source), start-half, n+2*half)
        white *= np.sqrt(10**(config.rin_db_hz/10)*config.sample_hz/2)
        delta = signal.fftconvolve(white, kernel, mode="valid")
        if np.min(delta) <= -1:
            raise ValueError("negative RIN power; no silent clipping permitted")
        amp = np.sqrt(1+delta)
    # Pure phase-noise ablation leaves the same random initial carrier phase.
    initial = _rng(seed, 12, source).uniform(-np.pi, np.pi)
    phase = np.full(n, initial)
    if config.noise.phase and not phase_irrelevant:
        rng = _rng(seed, 11, source)
        increments = rng.standard_normal(n)*np.sqrt(2*np.pi*config.linewidth_hz/config.sample_hz)
        phase = initial+np.cumsum(increments)
    return np.sqrt(config.laser_power_w)*amp*np.exp(1j*phase)


def _grid(symbols, config, scenario, seed, output_rows, window_slots=None):
    delay = reference_delay(config, scenario)
    first_slot, end_slot = (0, symbols) if window_slots is None else window_slots
    first_grid = int(np.floor((first_slot/config.rate_hz-config.warmup_s)*config.sample_hz))
    last_grid = int(np.ceil((end_slot/config.rate_hz+delay+config.warmup_s)*config.sample_hz))
    count = last_grid-first_grid+1
    # Conservative estimate for FFT/bases/fields and optional row variance.
    estimated = count*(400+8*output_rows)
    if count > config.max_fine_samples or estimated > config.max_working_bytes:
        raise MemoryError(f"continuous record needs {count} fine samples, estimated {estimated} bytes; do not split/reset physical streams")
    times = (first_grid+np.arange(count, dtype=np.float64))/config.sample_hz
    edges = np.arange(symbols, dtype=np.float64)/config.rate_hz
    if config.noise.tx_jitter:
        edges += _rng(seed, 1).standard_normal(symbols)*config.tx_jitter_s
    if np.any(np.diff(edges) <= 0):
        raise ValueError("TX jitter reordered physical edges")
    sample_times = (np.arange(first_slot, end_slot)+config.sample_phase)/config.rate_hz+delay
    sigma = config.rx_jitter_s
    if sigma is None:
        sigma = rx_jitter_for_duration(symbols/config.rate_hz+delay+2*config.warmup_s)
    if config.noise.rx_jitter:
        # One shared RX clock, independent of TX; all ports sample together.
        sample_times += normals_at(seed, (2,), first_slot, end_slot-first_slot)*sigma
    return times, edges, sample_times, float(sigma)


def _validate_inputs(inputs, weights):
    x = np.asarray(inputs, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if x.ndim != 2 or w.ndim != 2 or x.shape[1] != w.shape[1] or len(x) < 1:
        raise ValueError("inputs [symbols, inputs], weights [outputs, inputs] required")
    if max(w.shape) > 16:
        raise ValueError("one physical core has at most 16 inputs and 16 outputs")
    if np.any(~np.isfinite(x)) or np.any(~np.isfinite(w)) or np.max(abs(x)) > 1 or np.max(abs(w)) > 1:
        raise ValueError("finite normalized inputs and weights in [-1,1] required")
    return x, w


def _calibration_arrays(calibration, scenario, w, config, default_gain, policy="matched"):
    if policy not in {"matched", "frozen_reference"}:
        raise ValueError("unknown calibration policy")
    if calibration is None:
        return np.full(w.shape, default_gain), np.zeros(w.shape)
    if calibration.scenario != scenario or calibration.weights_sha256 != array_hash(w):
        raise ValueError("calibration scenario/weights mismatch")
    if calibration.config_sha256 != config_hash(config) and policy != "frozen_reference":
        raise ValueError("calibration operating-point mismatch")
    if calibration.gain_a.shape != w.shape or np.any(calibration.gain_a <= 0):
        raise ValueError("invalid calibration gain")
    return calibration.gain_a, calibration.offset_a


def _noise_samples(current, receiver, sample_times, config, seed, arm, trace_mask=None):
    shot = np.zeros_like(sample_times)
    thermal = np.zeros_like(sample_times)
    fine = {}
    start = int(round(receiver.times[0]*config.sample_hz))
    if config.noise.shot:
        innovation = normals_at(seed, (20, arm), start, len(current))*np.sqrt(Q*np.maximum(current+config.dark_current_a, 0)*config.sample_hz)
        filtered = receiver.filter(innovation)
        shot = receiver.sample(filtered, sample_times)
        if trace_mask is not None:
            fine["shot"] = filtered[trace_mask]
    if config.noise.thermal:
        sigma = np.sqrt(2*KB*config.temperature_k/config.load_ohm*config.sample_hz)
        innovation = normals_at(seed, (21, arm), start, len(current))*sigma
        filtered = receiver.filter(innovation, thermal=True)
        thermal = receiver.sample(filtered, sample_times)
        if trace_mask is not None:
            fine["thermal"] = filtered[trace_mask]
    if trace_mask is not None:
        fine.setdefault("shot", np.zeros(np.count_nonzero(trace_mask)))
        fine.setdefault("thermal", np.zeros(np.count_nonzero(trace_mask)))
    return shot, thermal, fine


def p256_nominal_gain(config):
    r = 10**(-config.input_er_db/10)
    routing_peak = 1-10**(-config.router_er_db/10)
    contrast = 1-10**(-config.weight_er_db/10)
    losses = (config.input_facet_db+config.output_facet_db+config.input_mzm_loss_db+
              config.router_loss_db+config.weight_loss_db+config.splitter_excess_db+
              config.straight_loss_db+config.extra_route_db)
    return config.responsivity_a_w*config.laser_power_w*attenuation(losses)/16*routing_peak*contrast*(1-r)


def passive_peak_bound(config, scenario):
    """Conservative deterministic field bound; excludes unbounded Gaussian RIN.

    Input MZM field <=sqrt(eta). Two router inputs and two delayed arms can
    interfere constructively. The bound need not be simultaneously attainable.
    It is used alongside actual noiseless photogenerated peaks, never to claim
    a Gaussian-noise realization supplies a guaranteed physical maximum.
    """
    common = (config.input_facet_db+config.output_facet_db+config.input_mzm_loss_db+
              config.splitter_excess_db+config.straight_loss_db+config.extra_route_db)
    if scenario == "P256":
        # Common-edge, identical-filter signed rails have T+ + T- <=1+r.
        # Unitary routing followed by one delayed arm yields at most twice
        # this norm at a single output, including the stored delayed energy.
        router_bound = 2*(1+10**(-config.input_er_db/10))
        weight_bound = 1.0
        power = config.laser_power_w/16*attenuation(common+config.router_loss_db+config.weight_loss_db)*router_bound*weight_bound
    elif scenario.startswith("L16"):
        power = config.laser_power_w/16*attenuation(common+config.l16_weight_mzm_loss_db)
    else:
        raise ValueError(scenario)
    return float(config.responsivity_a_w*power)


def _trace_mask(times, rate, symbols=16):
    return (times >= 0) & (times <= symbols/rate)


def _p256_input_bases(x, i, cfg, times, edges, seed):
    frequencies, _ = carrier_frequencies(cfg)
    route_phase = 2*np.pi*frequencies[0]*cfg.amzi_delay_s
    kr = coupler_kappa(cfg.router_er_db)
    route_scale = np.sqrt(attenuation(cfg.router_loss_db))
    post_loss = cfg.output_facet_db+cfg.splitter_excess_db+cfg.straight_loss_db+cfg.extra_route_db
    fanout_field = np.sqrt(attenuation(post_loss)/16)
    routed = []
    for rail in range(2):
        u = np.maximum(x[:, i] if rail == 0 else -x[:, i], 0)
        v = eo_voltage(command_voltage(u, cfg.vpi_v), edges, times, cfg.eo_hz)
        e = _laser(times, cfg, seed, 2*i+rail)*np.sqrt(attenuation(cfg.input_facet_db))
        if rail == 1 and cfg.router_static_balance:
            e *= np.sqrt(1-10**(-cfg.router_er_db/10))
        e *= mzm_field(v, cfg.vpi_v, cfg.input_er_db, cfg.input_mzm_loss_db)
        e *= np.exp(2j*np.pi*frequencies[rail]*times)
        d = delay_envelope(e, cfg.amzi_delay_s, cfg.sample_hz, frequencies[rail], times, cfg.delay_taps)
        routed.append(route_scale*((1j*np.sqrt(kr*(1-kr))*(e+np.exp(1j*route_phase)*d)) if rail == 0 else
                                   (-kr*e+(1-kr)*np.exp(1j*route_phase)*d))*fanout_field)
    e = routed[0]+routed[1]
    d = sum(delay_envelope(routed[r], cfg.amzi_delay_s, cfg.sample_hz, frequencies[r], times, cfg.delay_taps) for r in range(2))
    return intensity_basis(e, d)


def _weight_phase(weight, cfg):
    frequencies, _ = carrier_frequencies(cfg)
    phase = 2*np.pi*frequencies[0]*cfg.amzi_delay_s+np.arccos(weight)
    # Literal-wavelength sensitivity centers the two phase slopes, retaining
    # its |x| residual. A phase trim cannot change their phase separation.
    if cfg.wavelength_mode == "literal_reported":
        epsilon = 2*np.pi*(frequencies[0]-frequencies[1])*cfg.amzi_delay_s-np.pi
        phase -= epsilon/2
    return phase


def simulate_p256(inputs, weights, config=None, *, seed=0, calibration=None,
                  output_mode="products", trace_cell=(0, 0), calibration_policy="matched"):
    """One resident weight tile; no optical row summation.

    output_mode='rows' combines independent Gaussian receiver innovations by
    their conditional variance before applying the common linear filter. This
    is an equivalent CPU sampling algorithm for digital row sums, NOT physical
    current combining. Shared source fields/RIN and RX-clock correlation remain.
    Gaussian shot is an explicit approximation; low-count Poisson validation is
    required before using the low-power results in a scientific conclusion.
    """
    cfg = SimConfig() if config is None else config
    if calibration is not None:
        cfg = replace(cfg, sample_phase=calibration.sample_phase)
        if calibration.sample_offset_s is not None:
            cfg = replace(cfg, sample_phase=0.0, reference_delay_s=calibration.sample_offset_s)
    x, w = _validate_inputs(inputs, weights)
    n, k = x.shape
    rows = w.shape[0]
    if output_mode not in {"products", "rows"}:
        raise ValueError("output_mode must be products or rows")
    times, edges, samples, rx_sigma = _grid(n, cfg, "P256", seed, rows if output_mode == "rows" else 0)
    rx = Receiver(times, cfg)
    gain, offset = _calibration_arrays(calibration, "P256", w, cfg, p256_nominal_gain(cfg), calibration_policy)
    components = {name: np.zeros((n, rows, k)) for name in ("signal_a", "shot_a", "thermal_a")} if output_mode == "products" else {}
    row_signal = np.zeros((n, rows))
    row_shot_var = np.zeros((rows, len(times))) if output_mode == "rows" and cfg.noise.shot else None
    row_thermal_scale = np.zeros(rows)
    traces = {}
    peaks = np.zeros((rows, k, 2))
    means = np.zeros_like(peaks)
    frequencies, absolute = carrier_frequencies(cfg)
    mask = _trace_mask(times, cfg.rate_hz)
    for i in range(k):
        bases = _p256_input_bases(x, i, cfg, times, edges, seed)
        filtered = np.array([rx.filter(base*cfg.responsivity_a_w) for base in bases])
        sampled_bases = np.array([rx.sample(base, samples) for base in filtered])
        for j in range(rows):
            phase = _weight_phase(w[j, i], cfg)
            ca, cb = port_coefficients(phase, cfg.weight_er_db, cfg.weight_loss_db)
            ia = np.maximum((ca @ bases)*cfg.responsivity_a_w, 0)
            ib = np.maximum((cb @ bases)*cfg.responsivity_a_w, 0)
            peaks[j, i] = [ia.max(), ib.max()]
            score_mask = (times >= 0) & (times < n/cfg.rate_hz)
            means[j, i] = [ia[score_mask].mean(), ib[score_mask].mean()]
            sig = (ca-cb) @ sampled_bases
            if output_mode == "products":
                tm = mask if trace_cell == (j, i) else None
                sa, ta, fine_a = _noise_samples(ia, rx, samples, cfg, seed, 2*(j*16+i), tm)
                sb, tb, fine_b = _noise_samples(ib, rx, samples, cfg, seed, 2*(j*16+i)+1, tm)
                components["signal_a"][:, j, i] = sig
                components["shot_a"][:, j, i] = sa-sb
                components["thermal_a"][:, j, i] = ta-tb
            else:
                row_signal[:, j] += (sig-offset[j, i])/gain[j, i]
                if row_shot_var is not None:
                    row_shot_var[j] += Q*(ia+ib+2*cfg.dark_current_a)*cfg.sample_hz/gain[j, i]**2
                row_thermal_scale[j] += 2/gain[j, i]**2
            if trace_cell == (j, i):
                fa, fb = ca @ filtered, cb @ filtered
                traces = {"time_s": times[mask]+cfg.flight_delay_s,
                          "photo_a_a": ia[mask], "photo_b_a": ib[mask],
                          "filtered_a_a": fa[mask], "filtered_b_a": fb[mask],
                          "signal_difference_a": (fa-fb)[mask],
                          "sample_signal_a": sig.copy(), "cell": (j, i)}
                if output_mode == "products":
                    traces["receiver_total_a_a"] = fa[mask]+fine_a["shot"]+fine_a["thermal"]
                    traces["receiver_total_b_a"] = fb[mask]+fine_b["shot"]+fine_b["thermal"]
                    traces["difference_total_a"] = traces["receiver_total_a_a"]-traces["receiver_total_b_a"]
                    traces["normalized_total_product"] = (traces["difference_total_a"]-offset[j, i])/gain[j, i]
                    traces["shot_difference_a"] = fine_a["shot"]-fine_b["shot"]
                    traces["thermal_difference_a"] = fine_a["thermal"]-fine_b["thermal"]
    if output_mode == "products":
        total = sum(components.values())
        products = (total-offset)/gain
        row_values = products.sum(axis=2)
        components["signal_products"] = (components["signal_a"]-offset)/gain
    else:
        shot_rows, thermal_rows = np.zeros_like(row_signal), np.zeros_like(row_signal)
        for j in range(rows):
            if row_shot_var is not None:
                innovation = _rng(seed, 30, j).standard_normal(len(times))*np.sqrt(row_shot_var[j])
                shot_rows[:, j] = rx.sample(rx.filter(innovation), samples)
            if cfg.noise.thermal:
                variance = 2*KB*cfg.temperature_k/cfg.load_ohm*cfg.sample_hz*row_thermal_scale[j]
                innovation = _rng(seed, 31, j).standard_normal(len(times))*np.sqrt(variance)
                thermal_rows[:, j] = rx.sample(rx.filter(innovation, thermal=True), samples)
        components = {"signal_rows": row_signal, "shot_rows": shot_rows, "thermal_rows": thermal_rows}
        row_values = sum(components.values())
        products = None
    ideal = x[:, None, :]*w[None, :, :]
    metadata = {"scenario": "P256", "output_mode": output_mode, "config": asdict(cfg),
                "calibrated": calibration is not None, "seed": seed,
                "fine_samples": len(times), "receiver_jitter_s": rx_sigma,
                "physical_pd_count": 512, "active_simulated_pd_count": 2*rows*k,
                "physical_splitter_outputs": 16, "absolute_frequencies_hz": absolute.tolist(),
                "actual_wavelengths_m": (C0/absolute).tolist(),
                "reference_delay_s": reference_delay(cfg, "P256"),
                "flight_delay_scope": "coordinate offset only; unknown path not predicted",
                "photo_peak_a": peaks, "photo_mean_a": means,
                "noiseless_passive_peak_bound_a": passive_peak_bound(cfg, "P256"),
                "shot_model": "conditional Gaussian, filtered; low-count validity requires Poisson check",
                "upstream_components": "signal includes RIN/laser phase/TX and RX jitter; use explicit ablations, not additive independent surrogates",
                "row_sum_scope": "CPU digital sum; row-only Gaussian aggregation is a distribution-equivalent numerical shortcut",
                "gain_a": gain.copy(), "offset_a": offset.copy()}
    metadata.update(calibration_policy=calibration_policy,
                    calibration_origin_hash=None if calibration is None else calibration.config_sha256,
                    calibration_protocol=None if calibration is None else copy.deepcopy(calibration.protocol),
                    operating_point_hash=config_hash(cfg),
                    rin_bandlimit="1-THz cutoff approximated by 128-ps Kaiser-window FIR; fixed physical window across Fs")
    return SimResult(products, row_values, ideal if products is not None else None,
                     x @ w.T, components, samples+cfg.flight_delay_s, traces, metadata)


def l16_inverse_coefficients(input_er_db, weight_er_db):
    rx, rw = 10**(-input_er_db/10), 10**(-weight_er_db/10)
    denominator = (1-rx)*(1-rw)
    return np.array([4, -2*(1+rw), -2*(1+rx), (1+rx)*(1+rw)])/denominator


def l16_weight_er(config):
    return config.input_er_db if config.l16_weight_er_db is None else config.l16_weight_er_db


def l16_peak_gain(config):
    loss = (config.input_facet_db+config.output_facet_db+config.input_mzm_loss_db+
            config.l16_weight_mzm_loss_db+config.splitter_excess_db+
            config.straight_loss_db+config.extra_route_db)
    return config.responsivity_a_w*config.laser_power_w*attenuation(loss)/16


@lru_cache(maxsize=32)
def _stationary_covariances(rate_hz, sample_hz, pd_hz, rx_hz, cutoff_hz):
    """Sampled filtered white-noise covariance, including temporal lags.

    One-sided unit PSD. 64 symbol lags are retained, a further 64 lags test
    the tail. This optimization is admitted only when correlations are tiny
    after this support. It is specific to a settled L16 intensity, not P256.
    """
    max_lag = 64
    duration = 512/rate_hz
    size = fft.next_fast_len(int(np.ceil(duration*sample_hz)))
    f = fft.rfftfreq(size, 1/sample_hz)
    h_rx = rx_response(f, rx_hz)
    h_pd_rx = h_rx/(1+1j*f/pd_hz)
    half = int(np.ceil(64e-12*sample_hz))
    rin_fir = signal.firwin(2*half+1, cutoff_hz, fs=sample_hz, window=("kaiser", 8.6))
    rin_h = fft.rfft(rin_fir, n=size)
    spectra = {"shot": abs(h_pd_rx)**2, "thermal": abs(h_rx)**2,
               "rin": abs(h_pd_rx*rin_h)**2}
    result = {}
    grid_lag = np.arange(size//2+1)/sample_hz
    requested = np.arange(2*max_lag+1)/rate_hz
    for name, spectrum in spectra.items():
        covariance = fft.irfft(spectrum, n=size)*sample_hz/2
        sampled = np.interp(requested, grid_lag, covariance[:len(grid_lag)])
        tail_ratio = float(np.max(abs(sampled[max_lag+1:]))/sampled[0])
        if tail_ratio > 1e-7:
            raise ValueError("stationary sampled covariance tail is not negligible")
        result[name] = (sampled[:max_lag+1], tail_ratio)
    return result


def _covariance_gaussian(covariance, count, rng):
    """Circulant embedding of a finite-lag covariance; not iid noise."""
    size = fft.next_fast_len(max(2*count, 2*len(covariance)))
    embedding = np.zeros(size)
    embedding[:len(covariance)] = covariance
    embedding[-len(covariance)+1:] = covariance[1:][::-1]
    eigenvalues = fft.rfft(embedding).real
    if eigenvalues.min() < -1e-10*eigenvalues.max():
        raise ValueError("truncated covariance is not positive semidefinite")
    white = rng.standard_normal(size)
    return fft.irfft(fft.rfft(white)*np.sqrt(np.maximum(eigenvalues, 0)), n=size)[:count]


def simulate_l16_stationary(inputs, weights, config=None, *, seed=0,
                            calibration=None, encoding="three_pass",
                            calibration_policy="matched"):
    """Validated-candidate low-rate acceleration for settled L16 symbols.

    No AMZI, no intercarrier beat: the single laser phase cancels exactly.
    Preserves the full serial pass schedule and shared laser RIN across lanes.
    Noise uses integrated physical transfer functions and sampled covariance.
    It is a declared stationary approximation, never the P256 implementation.
    Fine traces must be generated separately by simulate_l16 and labeled as a
    separate reference realization; no sample polyline is a continuous trace.
    """
    cfg = SimConfig() if config is None else config
    if calibration is not None:
        cfg = replace(cfg, sample_phase=calibration.sample_phase)
        if calibration.sample_offset_s is not None:
            cfg = replace(cfg, sample_phase=0.0, reference_delay_s=calibration.sample_offset_s)
    if cfg.rate_hz > 5e9:
        raise ValueError("stationary L16 shortcut is restricted to <=5 GBd")
    x, w = _validate_inputs(inputs, weights)
    n, k = x.shape
    rows = w.shape[0]
    scenario = "L16-3pass" if encoding == "three_pass" else "L16-1pass"
    u, v, slots = l16_schedule(x, w, encoding)
    count = len(u)
    edges = np.arange(count)/cfg.rate_hz
    if cfg.noise.tx_jitter:
        edges += _rng(seed, 1).standard_normal(count)*cfg.tx_jitter_s
    delay = reference_delay(cfg, "L16")
    times = (np.arange(count)+cfg.sample_phase)/cfg.rate_hz+delay
    sigma = cfg.rx_jitter_s
    if sigma is None:
        sigma = rx_jitter_for_duration(count/cfg.rate_hz+delay+2*cfg.warmup_s)
    if cfg.noise.rx_jitter:
        times += normals_at(seed, (2,), 0, count)*sigma
    # Both electrodes have settled; sampled receiver has a causal 64-ps
    # margin after the latest actual (jittered/skewed) command transition.
    margin = times-edges-max(0.0, cfg.l16_skew_s)
    next_margin = np.r_[edges[1:]-times[:-1], np.inf]
    if margin.min() < 64e-12 or next_margin.min() < 20e-12:
        raise ValueError("stationary shortcut lacks settled margins; use full reference")
    gain, offset = _calibration_arrays(calibration, scenario, w, cfg, 1.0, calibration_policy)
    coefficients = l16_inverse_coefficients(cfg.input_er_db, l16_weight_er(cfg))
    # An EO voltage deviation <=Vpi exp(-2pi fc t), two MZM Lipschitz
    # bounds and the finite signed inverse. Receiver-tail error is separately
    # assessed by direct-reference validation; this is not a full error proof.
    eo_bound = float(2*np.pi*np.sum(abs(coefficients[:3]))*np.exp(-2*np.pi*cfg.eo_hz*(margin.min()-32e-12)))
    if eo_bound > 1e-5:
        raise ValueError("stationary deterministic EO bound exceeds tolerance")
    covs = _stationary_covariances(cfg.rate_hz, cfg.sample_hz, cfg.pd_hz, cfg.rx_hz, cfg.rin_cutoff_hz)
    # Unequal observation jitter affects off-diagonal noise covariance. At
    # these widely separated slots it is below the registered tail budget;
    # do not infer this for a high-rate stream or independent ADC clocks.
    max_offdiag = max(float(np.max(abs(cov[1:]))/cov[0]) for cov, _ in covs.values())
    if max_offdiag > 1e-5 or sigma > 300e-15:
        raise ValueError("stationary timing covariance approximation requires reference")
    common_rin = np.zeros(count)
    if cfg.noise.rin:
        common_rin = _covariance_gaussian(covs["rin"][0]*10**(cfg.rin_db_hz/10), count, _rng(seed, 60))
    components = {name: np.zeros((n, rows, k)) for name in ("signal_products", "shot_products", "thermal_products")}
    peak_gain = l16_peak_gain(cfg)
    r1, r2 = 10**(-cfg.input_er_db/10), 10**(-l16_weight_er(cfg)/10)
    a = r1+(1-r1)*u
    peaks, means = [], []
    for j in range(rows):
        b = r2+(1-r2)*v[j]
        current = peak_gain*a*b
        signal_values = current*(1+common_rin)/peak_gain
        shot_values, thermal_values = np.zeros(count), np.zeros(count)
        if cfg.noise.shot:
            stationary_unit = _covariance_gaussian(covs["shot"][0], count, _rng(seed, 61, j))
            shot_values = stationary_unit*np.sqrt(2*Q*(current+cfg.dark_current_a))/peak_gain
        if cfg.noise.thermal:
            thermal_values = _covariance_gaussian(covs["thermal"][0]*(4*KB*cfg.temperature_k/cfg.load_ohm), count, _rng(seed, 62, j))/peak_gain
        for index, (name, values) in enumerate(zip(components, (signal_values, shot_values, thermal_values))):
            measured = values[slots]
            if calibration is not None and calibration.branch_coefficients is not None:
                branch = calibration.branch_coefficients[j]
                if encoding == "three_pass":
                    recovered = np.einsum("p,npk->nk", branch[:3], measured*peak_gain)
                else:
                    recovered = branch[0]*measured[:, 0, :]*peak_gain
                    if index == 0:
                        recovered += branch[1]*(x+1)/2+branch[2]*(w[j]+1)/2
                if index == 0:
                    recovered += branch[3]
            elif encoding == "three_pass":
                recovered = np.einsum("p,npk->nk", coefficients[:3], measured)
                if index == 0:
                    recovered += coefficients[3]
            else:
                recovered = coefficients[0]*measured[:, 0, :]
                if index == 0:
                    recovered += coefficients[1]*(r1+(1-r1)*(x+1)/2)
                    recovered += coefficients[2]*(r2+(1-r2)*(w[j]+1)/2)+coefficients[3]
            components[name][:, j, :] = recovered
        peaks.append(float(current.max()))
        means.append(float(current.mean()))
    products = (sum(components.values())-offset)/gain
    metadata = {"scenario": scenario, "method": "stationary L16 sampled-covariance approximation",
                "config": asdict(cfg), "seed": seed, "fine_samples": 0,
                "receiver_jitter_s": sigma, "symbols_per_image": slots.shape[1]*k,
                "photo_peak_a": np.array(peaks), "photo_mean_a": np.array(means),
                "noiseless_passive_peak_bound_a": passive_peak_bound(cfg, scenario),
                "settled_margin_s": float(margin.min()), "eo_signed_error_bound": eo_bound,
                "sample_covariance_max_offdiagonal_ratio": max_offdiag,
                "sample_covariance_tail_ratios": {name: value[1] for name, value in covs.items()},
                "approximation_limits": "mean-rate Gaussian shot neglects RIN modulation of conditional shot variance; unequal jitter covariance below separated-slot bound; requires direct fine-grid distribution validation",
                "trace_scope": "no fine trace from this approximation; obtain a separately labeled reference realization",
                "gain_a": gain, "offset_a": offset, "calibration_policy": calibration_policy,
                "calibrated": calibration is not None, "peak_gain_a": peak_gain,
                "source_correlation": "one common sampled RIN process across every lane and pass; conditional receiver noises independent by lane",
                "calibration_origin_hash": None if calibration is None else calibration.config_sha256,
                "calibration_protocol": None if calibration is None else copy.deepcopy(calibration.protocol),
                "operating_point_hash": config_hash(cfg)}
    return SimResult(products, products.sum(axis=2), x[:, None, :]*w[None, :, :], x @ w.T,
                     components, times[slots]+cfg.flight_delay_s, {}, metadata)


def l16_schedule(inputs, weights, encoding="three_pass"):
    """Per image: K uv slots, then K u*1 slots, then K 1*v slots.

    This documented 3K-slot schedule preserves one continuous source/drive
    stream. Passes are not reset, and each load's noise persists through all
    passes. Independent time innovations do not erase source correlations.
    """
    x, w = _validate_inputs(inputs, weights)
    n, k = x.shape
    u, v = (x+1)/2, (w+1)/2
    if encoding == "three_pass":
        input_stream = np.stack([u, u, np.ones_like(u)], axis=1).reshape(-1)
        weight_blocks = np.stack([v, np.ones_like(v), v], axis=1)  # rows,pass,k
        weight_streams = np.tile(weight_blocks.reshape(w.shape[0], -1), (1, n))
        slots = np.arange(n*3*k).reshape(n, 3, k)
    elif encoding == "cpu_correction":
        input_stream = u.reshape(-1)
        weight_streams = np.tile(v, (1, n))
        slots = np.arange(n*k).reshape(n, 1, k)
    else:
        raise ValueError("encoding must be three_pass or cpu_correction")
    return input_stream, weight_streams, slots


def simulate_l16(inputs, weights, config=None, *, seed=0, calibration=None,
                 encoding="three_pass", trace_lane=0, calibration_policy="matched",
                 chunk_images=None, _window=None):
    cfg = SimConfig() if config is None else config
    scenario = "L16-3pass" if encoding == "three_pass" else "L16-1pass"
    if calibration is not None:
        cfg = replace(cfg, sample_phase=calibration.sample_phase)
        if calibration.sample_offset_s is not None:
            cfg = replace(cfg, sample_phase=0.0, reference_delay_s=calibration.sample_offset_s)
    x, w = _validate_inputs(inputs, weights)
    all_n, k = x.shape
    rows = w.shape[0]
    passes = 3 if encoding == "three_pass" else 1
    slots_per_image = passes*k
    # Bounded, overlapping physical-time windows. Counter-indexed laser and
    # receiver innovations make overlap identical; full-stream EO states and
    # edge jitter are evaluated, not restarted. Receiver margins truncate an
    # analog impulse tail and are checked against the unchunked reference.
    if _window is None:
        budget = min(cfg.max_fine_samples, cfg.max_working_bytes//400)
        margin = int(np.ceil((2*cfg.warmup_s+reference_delay(cfg, "L16"))*cfg.sample_hz))+4
        capacity = int((budget-margin)*cfg.rate_hz/(slots_per_image*cfg.sample_hz))
        if capacity < 1:
            raise MemoryError("one image plus physical history exceeds fine-grid budget")
        chunk = min(capacity, all_n if chunk_images is None else int(chunk_images))
        if chunk < 1:
            raise ValueError("chunk_images must be positive")
        if chunk < all_n:
            parts = [simulate_l16(x, w, cfg, seed=seed, calibration=calibration,
                                 encoding=encoding, trace_lane=trace_lane if left == 0 else None,
                                 calibration_policy=calibration_policy,
                                 _window=(left, min(left+chunk, all_n)))
                     for left in range(0, all_n, chunk)]
            first = parts[0]
            metadata = dict(first.metadata)
            metadata.update(chunk_count=len(parts), chunk_images=chunk,
                            chunk_method="overlap with global EO/edge states and counter-indexed RIN/PD innovations",
                            fine_samples=sum(p.metadata["fine_samples"] for p in parts),
                            photo_peak_a=np.max([p.metadata["photo_peak_a"] for p in parts], axis=0),
                            photo_mean_a=np.average([p.metadata["photo_mean_a"] for p in parts], axis=0,
                                                    weights=[len(p.rows) for p in parts]))
            return SimResult(np.concatenate([p.products for p in parts]),
                             np.concatenate([p.rows for p in parts]),
                             np.concatenate([p.ideal_products for p in parts]), x @ w.T,
                             {key: np.concatenate([p.components[key] for p in parts]) for key in first.components},
                             np.concatenate([p.sample_time_s for p in parts]), first.traces, metadata)
    left, right = (0, all_n) if _window is None else _window
    n = right-left
    window_slots = (left*slots_per_image, right*slots_per_image)
    u, v, slots = l16_schedule(x, w, encoding)
    slots = slots[left:right]-window_slots[0]
    times, edges, samples, sigma = _grid(len(u), cfg, "L16", seed, 0, window_slots)
    rx = Receiver(times, cfg)
    volts = eo_voltage(command_voltage(u, cfg.vpi_v), edges, times, cfg.eo_hz)
    source = _laser(times, cfg, seed, 0, phase_irrelevant=True)
    first = source*np.sqrt(attenuation(cfg.input_facet_db))*mzm_field(volts, cfg.vpi_v, cfg.input_er_db, cfg.input_mzm_loss_db)
    post_loss = cfg.output_facet_db+cfg.splitter_excess_db+cfg.straight_loss_db+cfg.extra_route_db
    first *= np.sqrt(attenuation(post_loss)/16)
    components = {name: np.zeros((n, rows, k)) for name in ("signal_products", "shot_products", "thermal_products")}
    raw_pass_components = {name: np.zeros((n, rows, passes, k)) for name in
                           ("raw_pass_signal_a", "raw_pass_shot_a", "raw_pass_thermal_a")}
    # L16 calibration is on the already finite-ER-inverted dimensionless product.
    gain, offset = _calibration_arrays(calibration, scenario, w, cfg, 1.0, calibration_policy)
    coefficients = l16_inverse_coefficients(cfg.input_er_db, l16_weight_er(cfg))
    scale = l16_peak_gain(cfg)
    traces, peaks, means = {}, [], []
    mask = _trace_mask(times, cfg.rate_hz, 3*k if encoding == "three_pass" else k)
    for j in range(rows):
        weight_voltage = eo_voltage(command_voltage(v[j], cfg.vpi_v), edges+cfg.l16_skew_s, times, cfg.eo_hz)
        final = first*mzm_field(weight_voltage, cfg.vpi_v, l16_weight_er(cfg), cfg.l16_weight_mzm_loss_db)
        current = cfg.responsivity_a_w*abs(final)**2
        filtered = rx.filter(current)
        signal_samples = rx.sample(filtered, samples)/scale
        shot, thermal, fine_noise = _noise_samples(current, rx, samples, cfg, seed, j,
                                                  mask if j == trace_lane else None)
        raw = [signal_samples, shot/scale, thermal/scale]
        for index, (name, values) in enumerate(zip(components, raw)):
            measured = values[slots]
            raw_pass_components[list(raw_pass_components)[index]][:, j, :, :] = measured*scale
            if calibration is not None and calibration.branch_coefficients is not None:
                branch = calibration.branch_coefficients[j]
                if encoding == "three_pass":
                    recovered = np.einsum("p,npk->nk", branch[:3], measured*scale)
                else:
                    recovered = branch[0]*measured[:, 0, :]*scale
                    if index == 0:
                        recovered += branch[1]*(x[left:right]+1)/2+branch[2]*(w[j]+1)/2
                if index == 0:
                    recovered += branch[3]
            elif encoding == "three_pass":
                recovered = np.einsum("p,npk->nk", coefficients[:3], measured)
                if index == 0:
                    recovered += coefficients[3]
            else:
                recovered = coefficients[0]*measured[:, 0, :]
                if index == 0:
                    r1, r2 = 10**(-cfg.input_er_db/10), 10**(-l16_weight_er(cfg)/10)
                    known_a = r1+(1-r1)*(x[left:right]+1)/2
                    known_b = r2+(1-r2)*(w[j]+1)/2
                    recovered += coefficients[1]*known_a+coefficients[2]*known_b+coefficients[3]
            components[name][:, j, :] = recovered
        peaks.append(float(current.max()))
        score_mask = (times >= window_slots[0]/cfg.rate_hz) & (times < window_slots[1]/cfg.rate_hz)
        means.append(float(current[score_mask].mean()))
        if j == trace_lane:
            traces = {"time_s": times[mask]+cfg.flight_delay_s, "photo_a": current[mask],
                      "filtered_a": filtered[mask], "input_voltage_v": volts[mask],
                      "weight_voltage_v": weight_voltage[mask], "sample_signal_normalized": signal_samples,
                      "slot_indices": slots.copy(), "lane": j,
                      "receiver_total_a": filtered[mask]+fine_noise["shot"]+fine_noise["thermal"],
                      "shot_a": fine_noise["shot"], "thermal_a": fine_noise["thermal"],
                      "trace_scope": "continuous raw pass receiver; signed products exist only after digital sampled recovery"}
    total = sum(components.values())
    products = (total-offset)/gain
    components["calibrated_signal_products"] = (components["signal_products"]-offset)/gain
    components.update(raw_pass_components)
    metadata = {"scenario": scenario, "config": asdict(cfg), "seed": seed,
                "calibrated": calibration is not None, "fine_samples": len(times),
                "receiver_jitter_s": sigma, "physical_pd_count": 16,
                "physical_splitter_outputs": 16, "active_simulated_pd_count": rows,
                "reference_delay_s": reference_delay(cfg, "L16"),
                "photo_peak_a": np.asarray(peaks), "photo_mean_a": np.asarray(means),
                "noiseless_passive_peak_bound_a": passive_peak_bound(cfg, scenario),
                "symbols_per_image": (3 if encoding == "three_pass" else 1)*k,
                "schedule": "per image: K uv, K u*1, K 1*v; continuous source/drive/filter states" if encoding == "three_pass" else "per image: K uv; actual CPU known-value correction",
                "source_correlation": "one continuous shared laser for all 16 lanes and all serial passes",
                "gain_dimension": "dimensionless after peak-current and exact ER inverse",
                "gain_a": gain.copy(), "offset_a": offset.copy(), "peak_gain_a": scale,
                "inverse_coefficients": coefficients.tolist(),
                "shot_model": "conditional Gaussian; physical independent time innovations, temporal covariance retained by filtering"}
    metadata.update(calibration_policy=calibration_policy,
                    calibration_origin_hash=None if calibration is None else calibration.config_sha256,
                    calibration_protocol=None if calibration is None else copy.deepcopy(calibration.protocol),
                    operating_point_hash=config_hash(cfg), chunk_count=1,
                    rin_bandlimit="1-THz cutoff approximated by 128-ps Kaiser-window FIR; fixed physical window across Fs")
    return SimResult(products, products.sum(axis=2), x[left:right, None, :]*w[None, :, :],
                     x[left:right] @ w.T, components, samples[slots]+cfg.flight_delay_s, traces, metadata)


def _fit_affine(observed, ideal, anchor_gain):
    mean_x, mean_y = ideal.mean(axis=0), observed.mean(axis=0)
    variance = np.mean((ideal-mean_x)**2, axis=0)
    covariance = np.mean((ideal-mean_x)*(observed-mean_y), axis=0)
    gain = np.full_like(variance, anchor_gain, dtype=np.float64)
    identifiable = variance > 1e-8
    gain[identifiable] = covariance[identifiable]/variance[identifiable]
    if np.any(~np.isfinite(gain)) or np.any(gain <= 0):
        raise ValueError("pilot produced nonpositive/invalid gain; operating point uncalibratable")
    return gain, mean_y-gain*mean_x


def _offset_grid(config, phases):
    if phases is not None:
        values = np.asarray(phases, dtype=np.float64)/config.rate_hz
    else:
        step = 1/(64*config.rate_hz)
        values = np.arange(int(np.ceil((1/config.rate_hz+20e-12)/step)))*step
    if len(values) == 0 or np.any(values < 0) or np.any(np.diff(values) <= 0):
        raise ValueError("ordered nonnegative sample offsets required")
    return values


def _p256_calibration_moments(pilot, weights, cfg, seed, offsets):
    """One continuous optical/noise record reused for every candidate t0.

    Only sufficient statistics [t0,output,input] are retained; never materialize
    all 64+ phases times all cells times all 4096 samples simultaneously.
    """
    x, w = _validate_inputs(pilot, weights)
    cfg = replace(cfg, sample_phase=0.0, reference_delay_s=0.0)
    times, edges, base_samples, _ = _grid(len(x), cfg, "P256", seed, 0)
    queries = base_samples[None, :]+offsets[:, None]
    rx = Receiver(times, cfg)
    shape = (len(offsets), *w.shape)
    means, variances, covariances = [np.empty(shape) for _ in range(3)]
    xmean = x.mean(axis=0)
    centered = x-xmean
    for i in range(w.shape[1]):
        bases = _p256_input_bases(x, i, cfg, times, edges, seed)
        sampled = np.array([rx.sample(rx.filter(b*cfg.responsivity_a_w), queries) for b in bases])
        for j in range(w.shape[0]):
            ca, cb = port_coefficients(_weight_phase(w[j, i], cfg), cfg.weight_er_db, cfg.weight_loss_db)
            ia = np.maximum((ca @ bases)*cfg.responsivity_a_w, 0)
            ib = np.maximum((cb @ bases)*cfg.responsivity_a_w, 0)
            sa, ta, _ = _noise_samples(ia, rx, queries, cfg, seed, 2*(j*16+i))
            sb, tb, _ = _noise_samples(ib, rx, queries, cfg, seed, 2*(j*16+i)+1)
            observed = np.einsum("b,bpn->pn", ca-cb, sampled)+sa-sb+ta-tb
            mean = observed.mean(axis=1)
            means[:, j, i] = mean
            variances[:, j, i] = np.mean((observed-mean[:, None])**2, axis=1)
            covariances[:, j, i] = np.mean(observed*centered[None, :, i], axis=1)
    return means, variances, covariances


def calibrate_p256(weights, config=None, *, seed=90210, pilot_count=4096, phases=None):
    """Each cell gets +1 and -1 anchors of full pilot length; resident W only
    fits offset. One global t0 search reuses each acquisition's fields/noise.

    Default t0 is [0,T+20ps) in T/64 increments, with no extra group delay.
    Explicit phases are a short engineering-test grid in units of T.
    """
    cfg = SimConfig() if config is None else config
    w = np.asarray(weights, dtype=np.float64)
    pilot = _rng(seed, 40).uniform(-1, 1, (pilot_count, w.shape[1]))
    offsets = _offset_grid(cfg, phases)
    plus = _p256_calibration_moments(pilot, np.ones_like(w), cfg, seed+100, offsets)
    minus = _p256_calibration_moments(pilot, -np.ones_like(w), cfg, seed+200, offsets)
    resident = _p256_calibration_moments(pilot, w, cfg, seed+300, offsets)
    xmean, xvar = pilot.mean(axis=0), pilot.var(axis=0)
    gains = (plus[2]-minus[2])/(2*xvar[None, None, :])
    offsets_fit = resident[0]-gains*w[None, :, :]*xmean[None, None, :]
    valid = np.all(np.isfinite(gains) & (gains > 0), axis=(1, 2))
    errors = np.full(len(offsets), np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        squared = resident[1]/gains**2+w[None, :, :]**2*xvar[None, None, :]-2*w[None, :, :]*resident[2]/gains
    errors[valid] = np.mean(np.maximum(squared[valid], 0), axis=(1, 2))
    if not np.any(np.isfinite(errors)):
        raise ValueError("all pilot sample offsets have invalid anchor gains")
    best = int(np.argmin(errors))  # ordered grid => earliest exact tie
    scores = {format(t, ".17g"): float(e) if np.isfinite(e) else None for t, e in zip(offsets, errors)}
    return Calibration("P256", gains[best], offsets_fit[best], 0.0,
                       float(np.median(gains[best])), seed, pilot_count,
                       array_hash(w), config_hash(cfg), scores,
                       sample_offset_s=float(offsets[best]), method="per-cell +/-1 anchors; resident offset; 3 full-length pilot acquisitions; resident W -> +1 -> -1 -> W, three programming events",
                       protocol={"pilot_input_sha256": array_hash(pilot), "acquisition_symbols": 3*pilot_count,
                                 "weight_reprogramming_events": 3,
                                 "initial_weight_state": "resident W",
                                 "weight_programming_sequence": ["resident W", "+1", "-1", "resident W"],
                                 "noise": asdict(cfg.noise), "sample_hz": cfg.sample_hz,
                                 "delay_taps": cfg.delay_taps, "t0_step_s": 1/(64*cfg.rate_hz),
                                 "independent_acquisition_noise_seeds": [seed+100, seed+200, seed+300]})


def calibrate_l16(weights, config=None, *, seed=90210, pilot_count=4096,
                  phases=None, encoding="three_pass", method="full_grid"):
    """4096 independent scalar (x,w_j) triples, one LS model per lane.

    Calibration groups are interleaved uv,u*1,1*v; the task schedule remains
    K uv then K u*1 then K 1*v per image. The resulting ISI mismatch is kept.
    All t0 candidates sample the same continuous field/noise records. Input
    and weights vary independently so even a zero/constant task row has an
    identifiable calibration. No task/validation/test output enters the fit.
    """
    cfg = SimConfig() if config is None else config
    if method != "full_grid":
        raise ValueError("branch-LS calibration currently requires full_grid reference")
    w = np.asarray(weights, dtype=np.float64)
    rows = w.shape[0]
    x = _rng(seed, 50).uniform(-1, 1, pilot_count)
    wp = _rng(seed, 51).uniform(-1, 1, (rows, pilot_count))
    u, v = (x+1)/2, (wp+1)/2
    passes = 3 if encoding == "three_pass" else 1
    if encoding == "three_pass":
        us = np.stack([u, u, np.ones_like(u)], axis=1).reshape(-1)
        vs = np.stack([v, np.ones_like(v), v], axis=2).reshape(rows, -1)
    elif encoding == "cpu_correction":
        us, vs = u, v
    else:
        raise ValueError("unknown L16 encoding")
    offsets = _offset_grid(cfg, phases)
    xtx = np.zeros((len(offsets), rows, 4, 4))
    xty = np.zeros((len(offsets), rows, 4))
    yy = np.zeros(rows)
    numerical_scale = np.array([l16_peak_gain(cfg)]*passes + [1.0]*(4-passes))
    if passes == 1:
        numerical_scale = np.array([l16_peak_gain(cfg), 1., 1., 1.])
    budget = min(cfg.max_fine_samples, cfg.max_working_bytes//400)
    margin = int(np.ceil((2*cfg.warmup_s+20e-12)*cfg.sample_hz))+4
    groups_per_chunk = int((budget-margin)*cfg.rate_hz/(passes*cfg.sample_hz))
    if groups_per_chunk < 1:
        raise MemoryError("one calibration group cannot fit the physical fine-grid budget")
    base_cfg = replace(cfg, reference_delay_s=0.0, sample_phase=0.0)
    for left in range(0, pilot_count, groups_per_chunk):
        right = min(left+groups_per_chunk, pilot_count)
        times, edges, base_samples, _ = _grid(len(us), base_cfg, "L16", seed+1, 0, (left*passes, right*passes))
        queries = base_samples[None, :]+offsets[:, None]
        rx = Receiver(times, base_cfg)
        vx = eo_voltage(command_voltage(us, cfg.vpi_v), edges, times, cfg.eo_hz)
        first = _laser(times, cfg, seed+1, 0, phase_irrelevant=True)
        first *= np.sqrt(attenuation(cfg.input_facet_db))*mzm_field(vx, cfg.vpi_v, cfg.input_er_db, cfg.input_mzm_loss_db)
        first *= np.sqrt(attenuation(cfg.output_facet_db+cfg.splitter_excess_db+cfg.straight_loss_db+cfg.extra_route_db)/16)
        for j in range(rows):
            vw = eo_voltage(command_voltage(vs[j], cfg.vpi_v), edges+cfg.l16_skew_s, times, cfg.eo_hz)
            current = cfg.responsivity_a_w*abs(first*mzm_field(vw, cfg.vpi_v, l16_weight_er(cfg), cfg.l16_weight_mzm_loss_db))**2
            observed = rx.sample(rx.filter(current), queries)
            shot, thermal, _ = _noise_samples(current, rx, queries, cfg, seed+1, j)
            measured = (observed+shot+thermal).reshape(len(offsets), right-left, passes)
            if passes == 3:
                design = np.concatenate([measured, np.ones((*measured.shape[:2], 1))], axis=2)
            else:
                known_u = np.broadcast_to(u[left:right], measured.shape[:2])
                known_v = np.broadcast_to(v[j, left:right], measured.shape[:2])
                design = np.stack([measured[:, :, 0], known_u, known_v, np.ones_like(known_u)], axis=2)
            design /= numerical_scale
            target = x[left:right]*wp[j, left:right]
            xtx[:, j] += np.einsum("pni,pnj->pij", design, design)
            xty[:, j] += np.einsum("pni,n->pi", design, target)
            yy[j] += np.dot(target, target)
    coefficients = np.empty_like(xty)
    errors = np.empty(len(offsets))
    for p in range(len(offsets)):
        mse = []
        for j in range(rows):
            beta, _, rank, _ = np.linalg.lstsq(xtx[p, j], xty[p, j], rcond=1e-12)
            if rank < 4:
                mse.append(np.inf)
            else:
                mse.append(max(0., (yy[j]-2*np.dot(beta, xty[p, j])+beta @ xtx[p, j] @ beta)/pilot_count))
            coefficients[p, j] = beta/numerical_scale
        errors[p] = np.mean(mse)
    if not np.any(np.isfinite(errors)):
        raise ValueError("L16 branch pilot is not identifiable at any t0")
    best = int(np.argmin(errors))
    scenario = "L16-3pass" if passes == 3 else "L16-1pass"
    scores = {format(t, ".17g"): float(e) if np.isfinite(e) else None for t, e in zip(offsets, errors)}
    return Calibration(scenario, np.ones_like(w), np.zeros_like(w), 0., 1., seed,
                       pilot_count, array_hash(w), config_hash(cfg), scores,
                       sample_offset_s=float(offsets[best]), branch_coefficients=coefficients[best],
                       method="per-physical-lane independent-triple multivariate LS",
                       protocol={"pilot_input_sha256": array_hash(x), "pilot_weights_sha256": array_hash(wp),
                                 "noise": asdict(cfg.noise), "sample_hz": cfg.sample_hz,
                                 "delay_taps": cfg.delay_taps,
                                 "acquisition_symbols": passes*pilot_count,
                                 "calibration_schedule": "scalar triples interleaved uv,u*1,1*v" if passes == 3 else "one scalar uv pass",
                                 "task_schedule": "per image: K uv, K u*1, K 1*v" if passes == 3 else "per image: K uv",
                                 "t0_step_s": 1/(64*cfg.rate_hz)})


def error_metrics(observed, ideal, full_span=2.0):
    error = np.asarray(observed)-np.asarray(ideal)
    rmse = float(np.sqrt(np.mean(error**2)))
    return {"rmse": rmse, "nrmse": rmse/full_span, "bias": float(error.mean()),
            "std": float(error.std()), "mae": float(np.mean(abs(error))),
            "max_abs": float(np.max(abs(error))), "full_span": full_span}
