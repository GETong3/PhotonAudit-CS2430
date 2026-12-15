"""Unpromoted causal receiver candidate; the reviewed TFLN core is unchanged.

Sample the causal continuous impulse h_c(n/Fs)/Fs, then perform zero-padded
linear FFT convolution. No DC gain correction, bilinear transform, or hidden
FOH/sinc compensation is applied. The resulting discrete response includes
the small, explicitly assessed continuous-H aliases.
"""
from dataclasses import dataclass

import numpy as np
from scipy import fft, integrate, signal

from photonaudit import tfln_sim as physics


@dataclass(frozen=True)
class ImpulseEvidence:
    path: str
    sample_hz: float
    support_s: float
    continuous_dc_gain: float
    sampled_dc_gain: float
    sample_zero: float
    peak_coefficient: float
    tail_coefficient_bound: float
    tail_l1_bound: float
    continuous_neb_hz: float
    sampled_neb_hz: float
    quadrature_error_hz: float


def poles_and_residues(config, *, thermal=False):
    """Use inverse picoseconds to avoid ill-conditioned Hz-polynomials.

    For H(s)=prod(-p)/(prod(s-p)), simple-pole residue R_i is
    prod(-p)/prod_{j!=i}(p_i-p_j). The analog response has unit DC gain.
    """
    _, poles, _ = signal.besselap(4, norm="mag")
    poles = poles*(2*np.pi*config.rx_hz*1e-12)
    if not thermal:
        poles = np.r_[poles, -2*np.pi*config.pd_hz*1e-12]
    numerator = np.prod(-poles)
    residues = np.array([numerator/np.prod(pole-np.delete(poles, index))
                         for index, pole in enumerate(poles)])
    if np.any(poles.real >= 0):
        raise ValueError("receiver must be strictly stable")
    return poles, residues


def continuous_impulse(times_s, config, *, thermal=False):
    """Causal current impulse in 1/s. h(0)=0 analytically for order >=2."""
    times = np.asarray(times_s, dtype=np.float64)
    poles, residues = poles_and_residues(config, thermal=thermal)
    output = np.zeros_like(times)
    positive = times > 0
    if np.any(positive):
        response = np.zeros(np.count_nonzero(positive), dtype=np.complex128)
        for pole, residue in zip(poles, residues):
            response += residue*np.exp(pole*times[positive]*1e12)
        imaginary = float(np.max(abs(response.imag)))
        real_scale = max(float(np.max(abs(response.real))), 1e-30)
        if imaginary > 1e-11*real_scale:
            raise ArithmeticError("conjugate-pole impulse failed realness check")
        output[positive] = response.real*1e12
    return output


def analog_neb(config, *, thermal=False):
    fc = config.rx_hz
    def integrand(u):
        return float(abs(physics.receiver_response([fc*u], config, include_pd=not thermal)[0])**2)
    value, error = integrate.quad(integrand, 0, np.inf, epsabs=1e-10, epsrel=1e-10, limit=300)
    return float(value*fc), float(error*fc)


def sampled_impulse(config, *, thermal=False, relative_tail_tolerance=1e-12):
    """Generate the exact sampled impulse and a pole-envelope tail bound.

    The omitted discrete tail has a geometric-series L1 bound; no sampled
    coefficient or DC sum is rescaled. Support is at least the already declared
    warmup duration, and is extended if its bound is not sufficient.
    """
    if not 0 < relative_tail_tolerance < 1:
        raise ValueError("tail tolerance must be between zero and one")
    dt_ps = 1e12/config.sample_hz
    poles, residues = poles_and_residues(config, thermal=thermal)
    samples = max(16, int(np.ceil(config.warmup_s*config.sample_hz)))
    for _ in range(16):
        times = np.arange(samples)/config.sample_hz
        impulse = continuous_impulse(times, config, thermal=thermal)/config.sample_hz
        peak = float(np.max(abs(impulse)))
        first_omitted_ps = samples*dt_ps
        amplitude = abs(residues)*np.exp(poles.real*first_omitted_ps)*dt_ps
        tail_peak = float(np.sum(amplitude))
        tail_l1 = float(np.sum(amplitude/(-np.expm1(poles.real*dt_ps))))
        if peak > 0 and tail_peak <= relative_tail_tolerance*peak and tail_l1 <= relative_tail_tolerance:
            break
        samples *= 2
    else:
        raise ArithmeticError("cannot bound the receiver impulse tail")
    dc_complex = np.sum(-residues/poles)
    if abs(dc_complex.imag) > 1e-12 or abs(dc_complex.real-1) > 1e-12:
        raise ArithmeticError("analog unit-DC identity failed")
    neb, error = analog_neb(config, thermal=thermal)
    evidence = ImpulseEvidence(
        path="thermal_RX" if thermal else "signal_shot_PD_RX",
        sample_hz=config.sample_hz, support_s=samples/config.sample_hz,
        continuous_dc_gain=float(dc_complex.real), sampled_dc_gain=float(np.sum(impulse)),
        sample_zero=float(impulse[0]), peak_coefficient=peak,
        tail_coefficient_bound=tail_peak, tail_l1_bound=tail_l1,
        continuous_neb_hz=neb,
        sampled_neb_hz=float(config.sample_hz/2*np.sum(impulse**2)),
        quadrature_error_hz=error)
    return impulse, evidence


def discrete_response(impulse, sample_hz, frequency_hz):
    f = np.atleast_1d(frequency_hz).astype(np.float64)
    n = np.arange(len(impulse))
    return np.exp(-2j*np.pi*f[:, None]*n[None, :]/sample_hz) @ impulse


class CausalReceiverCandidate:
    """Drop-in candidate for Receiver's filter/sample surface, not activated.

    The six-point sampling method is the frozen core's exact method. Replacing
    a production Receiver requires an explicit reviewed source change; importing
    this module never replaces or monkeypatches the existing implementation.
    """
    sample = physics.Receiver.sample

    def __init__(self, times_s, config):
        self.times = np.asarray(times_s, dtype=np.float64)
        self.config = config
        self.impulse_signal, self.signal_evidence = sampled_impulse(config)
        self.impulse_thermal, self.thermal_evidence = sampled_impulse(config, thermal=True)
        self.nfft = fft.next_fast_len(len(self.times)+max(len(self.impulse_signal), len(self.impulse_thermal))-1)
        self.h_signal = fft.rfft(self.impulse_signal, n=self.nfft)
        self.h_thermal = fft.rfft(self.impulse_thermal, n=self.nfft)

    def filter(self, values, *, thermal=False):
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 1 or len(values) != len(self.times):
            raise ValueError("one real current per fine-grid time required")
        h = self.h_thermal if thermal else self.h_signal
        return fft.irfft(fft.rfft(values, n=self.nfft)*h, n=self.nfft)[:len(values)]
