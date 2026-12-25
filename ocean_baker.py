"""Height maps from a handful of waves given by formula. For displacement maps and whole seas use the oceanbaker package.

    from ocean_baker import GerstnerWaveModel, StokesWaveModel, bake_eulerian_heightfield
    X, Z, Y = bake_eulerian_heightfield(512, 200.0, [StokesWaveModel(100, 5, [1, 0]), GerstnerWaveModel(10, 0.5, 0.8, [0, 1])])

direction says which way a wave runs; its length does not matter, because the wavelength says the rest.
"""
from abc import ABC, abstractmethod
import numpy as np
from oceanbaker.bake import bake

GRAVITY = 9.81


class BaseWaveModel(ABC):
    @abstractmethod
    def evaluate(self, U, V, time=0.0):
        """(push x, lift, push z) and the slopes of the push (xx, xz, zx, zz) at resting places U, V."""

    @property
    @abstractmethod
    def wavelength(self): ...


class GerstnerWaveModel(BaseWaveModel):
    """Water going round in circles. steepness: the push times k; amplitude times k is what water does, 1 is the point of breaking."""

    def __init__(self, wavelength, amplitude, steepness, direction, phase=0.0):
        self._wavelength, self.amplitude, self.steepness, self.phase_offset = float(wavelength), float(amplitude), float(steepness), float(phase)
        d = np.asarray(direction, float); self.k_mag = 2 * np.pi / self._wavelength; self.k_hat = d / max(np.linalg.norm(d), 1e-30); self.direction = self.k_hat * self.k_mag
        self.w_freq = np.sqrt(GRAVITY * self.k_mag); self.raised = 0.0

    @property
    def wavelength(self): return self._wavelength

    def evaluate(self, U, V, time=0.0):
        p = U * self.direction[0] + V * self.direction[1] - self.w_freq * time + self.phase_offset; s, c = np.sin(p), np.cos(p); a, b = self.k_hat; push = self.steepness / self.k_mag; q = -self.steepness * c
        return (-a * push * s, self.amplitude * c + self.raised, -b * push * s), (q * a * a, q * a * b, q * b * a, q * b * b)


class StokesWaveModel(GerstnerWaveModel):
    """A steep wave as water makes it: sharp crest, flat trough, and faster than a gentle one.

    Seen as a height map, water going round in circles already has the shape of a Stokes wave to third order, so nothing is added to it.
    (The March version added the second harmonic on top, which counted it twice.) The surface is raised so that its mean level is zero."""

    def __init__(self, wavelength, amplitude, direction, phase=0.0):
        k = 2 * np.pi / wavelength; super().__init__(wavelength, amplitude, k * amplitude, direction, phase); self.w_freq *= 1 + 0.5 * (k * amplitude) ** 2; self.raised = 0.5 * k * amplitude ** 2


def as_model(w):
    return GerstnerWaveModel(w["wavelength"], w["amplitude"], w.get("steepness", 0.0), w["direction"], w.get("phase", 0.0)) if isinstance(w, dict) else w


class RayleighSpectrumSampler:
    """Random waves whose heights follow a Rayleigh distribution. For a sea with a real spectrum use oceanbaker.wind_sea."""

    @staticmethod
    def sample(num_waves, min_wl, max_wl, significant_height, model_type=GerstnerWaveModel, seed=None):
        r = np.random.RandomState(seed); sigma = significant_height / 4 / np.sqrt(num_waves); out = []
        for _ in range(num_waves):
            a = sigma * np.sqrt(-2 * np.log(r.uniform(1e-6, 1.0))); wl = r.uniform(min_wl, max_wl); t = r.uniform(0, 2 * np.pi); d = [np.cos(t), np.sin(t)]; ph = r.uniform(0, 2 * np.pi)
            out.append(GerstnerWaveModel(wl, a, min(1.5 * 2 * np.pi / wl * a, 0.8), d, ph) if model_type is GerstnerWaveModel else StokesWaveModel(wl, a, d, ph))
        return out


def evaluate_spectrum(U, V, wave_models, time=0.0):
    D, J = np.zeros((3,) + np.shape(U)), np.zeros((4,) + np.shape(U))
    for w in wave_models:
        d, j = as_model(w).evaluate(U, V, time)
        for q in range(3): D[q] += d[q]
        for q in range(4): J[q] += j[q]
    return tuple(D), tuple(J)


def evaluate_gerstner_with_jacobian(U, V, waves, time=0.0):
    (dx, dy, dz), J = evaluate_spectrum(U, V, waves, time); return dx, dy, dz, J


def check_breaking_limit(target_res, domain_size, wave_models, time=0.0):
    """The least squeeze anywhere: above 0 the surface is a height map already, below 0 crests have turned over."""
    U, V = np.meshgrid(np.linspace(0, domain_size, target_res), np.linspace(0, domain_size, target_res)); _, (xx, xz, zx, zz) = evaluate_spectrum(U, V, wave_models, time)
    return float(((1 + xx) * (1 + zz) - xz * zx).min())


def bake_eulerian_heightfield(target_res, domain_size, wave_models, time=0.0, max_iter=15, tol=1e-9, return_stats=False, return_rest=False, breaking="top"):
    """X, Z and the height Y on a square grid whose first and last points lie on the edges of the domain.

    breaking: "top" takes the upper surface where a crest has turned over, "error" stops there.
    return_stats adds the worst miss of the inversion and the number of steps.  return_rest adds the resting places U, V."""
    models = [as_model(w) for w in wave_models]; step = domain_size / (target_res - 1); reach = sum(m.steepness / m.k_mag for m in models)
    if breaking == "error" and check_breaking_limit(min(2 * target_res, 2048), domain_size, models, time) <= 0: raise ValueError("a crest has turned over")
    # a first answer from the surface drawn from above, on a patch wide enough that its edges do not matter
    pad = int(np.ceil(2.2 * reach / step)) + 3; n = target_res + 2 * pad; fine = int(np.clip(np.ceil(step / (min(m.wavelength for m in models) / 16)), 1, 8)); side = n * step; at = (np.arange(n * fine) + 0.5) * side / (n * fine) - (pad + 0.5) * step
    U, V = np.meshgrid(at, at); (dx, dy, dz), _ = evaluate_spectrum(U, V, models, time); r = bake(dx, dy, dz, side, n, exact=False); cut = slice(pad, pad + target_res)
    line = np.arange(target_res) * step; X, Z = np.meshgrid(line, line); U, V, drawn = X + r.rest_x[cut, cut], Z + r.rest_z[cut, cut], r.height[cut, cut]; U0, V0 = U.copy(), V.copy(); room = 2.0 * step / fine; steps = 0
    for steps in range(1, max_iter + 1):               # then exactly, from the formula
        (dx, dy, dz), (xx, xz, zx, zz) = evaluate_spectrum(U, V, models, time); fx, fz = U + dx - X, V + dz - Z; miss = np.abs(fx) + np.abs(fz)
        if miss.max() < tol: break
        det = (1 + xx) * (1 + zz) - xz * zx; det = np.where(np.abs(det) < 1e-6, 1e-6, det); su, sv = ((1 + zz) * fx - xz * fz) / det, ((1 + xx) * fz - zx * fx) / det; big = np.maximum(np.hypot(su, sv) / room, 1); U, V = U - su / big, V - sv / big
    (dx, dy, dz), _ = evaluate_spectrum(U, V, models, time); miss = np.abs(U + dx - X) + np.abs(V + dz - Z); lost = (miss > 1e-6 * domain_size) | (np.hypot(U - U0, V - V0) > 4 * room); Y = np.where(lost, drawn, dy); miss = np.where(lost, 0, miss)
    out = (X, Z, Y); out += (float(miss.max()), steps) if return_stats else (); return out + ((np.where(lost, U0, U), np.where(lost, V0, V)) if return_rest else ())
