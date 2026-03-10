import numpy as np
from abc import ABC, abstractmethod

class BaseWaveModel(ABC):
    @abstractmethod
    def evaluate(self, U, V, time=0.0):
        pass

    @property
    @abstractmethod
    def wavelength(self):
        pass

class GerstnerWaveModel(BaseWaveModel):
    def __init__(self, wavelength, amplitude, steepness, direction, phase=0.0):
        self._wavelength = wavelength
        self.amplitude = amplitude
        self.steepness = steepness
        self.direction = np.array(direction)
        self.k_mag = np.linalg.norm(self.direction)
        self.k_hat = self.direction / self.k_mag if self.k_mag > 0 else np.zeros(2)
        self.phase_offset = phase
        self.w_freq = np.sqrt(9.81 * self.k_mag)

    @property
    def wavelength(self):
        return self._wavelength

    def evaluate(self, U, V, time=0.0):
        phase = (U * self.direction[0] + V * self.direction[1]) - self.w_freq * time + self.phase_offset
        sin_p, cos_p = np.sin(phase), np.cos(phase)
        chop = self.steepness / self.k_mag if self.k_mag > 0 else 0
        dx = -self.k_hat[0] * chop * sin_p
        dz = -self.k_hat[1] * chop * sin_p
        dy = self.amplitude * cos_p
        common = -self.steepness * cos_p
        Jxx = common * self.k_hat[0] * self.k_hat[0]
        Jxz = common * self.k_hat[0] * self.k_hat[1]
        Jzx = common * self.k_hat[1] * self.k_hat[0]
        Jzz = common * self.k_hat[1] * self.k_hat[1]
        return (dx, dy, dz), (Jxx, Jxz, Jzx, Jzz)

class StokesWaveModel(BaseWaveModel):
    def __init__(self, wavelength, amplitude, direction, phase=0.0):
        self._wavelength = wavelength
        self.amplitude = amplitude
        self.direction = np.array(direction)
        self.k_mag = np.linalg.norm(self.direction)
        self.k_hat = self.direction / self.k_mag if self.k_mag > 0 else np.zeros(2)
        self.phase_offset = phase
        self.w_freq = np.sqrt(9.81 * self.k_mag)
        self.coeff_2nd = 0.5 * self.k_mag * (self.amplitude**2)
        self.steepness = self.k_mag * self.amplitude

    @property
    def wavelength(self):
        return self._wavelength

    def evaluate(self, U, V, time=0.0):
        phase = (U * self.direction[0] + V * self.direction[1]) - self.w_freq * time + self.phase_offset
        p2 = 2.0 * phase
        sin_p, cos_p = np.sin(phase), np.cos(phase)
        sin_2p, cos_2p = np.sin(p2), np.cos(p2)
        dy = self.amplitude * cos_p + self.coeff_2nd * cos_2p
        chop_1st, chop_2nd = self.amplitude, self.coeff_2nd
        dx = -self.k_hat[0] * (chop_1st * sin_p + chop_2nd * sin_2p)
        dz = -self.k_hat[1] * (chop_1st * sin_p + chop_2nd * sin_2p)
        S = self.steepness
        common = - (S * cos_p + (S**2) * cos_2p)
        Jxx = common * self.k_hat[0] * self.k_hat[0]
        Jxz = common * self.k_hat[0] * self.k_hat[1]
        Jzx = common * self.k_hat[1] * self.k_hat[0]
        Jzz = common * self.k_hat[1] * self.k_hat[1]
        return (dx, dy, dz), (Jxx, Jxz, Jzx, Jzz)

class RayleighSpectrumSampler:
    """
    Statistically samples wave amplitudes and phases to create a random sea.
    """
    @staticmethod
    def sample(num_waves, min_wl, max_wl, significant_height, model_type=GerstnerWaveModel, seed=None):
        if seed is not None: np.random.seed(seed)
        
        # Rayleigh parameter sigma
        # Significant height H_s approx 4 * sigma_surface
        # Variance sigma_s^2 = sum(amplitude_i^2 / 2)
        total_variance = (significant_height / 4.0)**2
        var_per_wave = total_variance / num_waves
        sigma_rayleigh = np.sqrt(var_per_wave)
        
        models = []
        for _ in range(num_waves):
            # Sample amplitude from Rayleigh distribution
            # A = sigma * sqrt(-2 * ln(U)) where U is Uniform(0,1)
            amplitude = sigma_rayleigh * np.sqrt(-2 * np.log(np.random.uniform(1e-6, 1.0)))
            
            wavelength = np.random.uniform(min_wl, max_wl)
            angle = np.random.uniform(0, 2 * np.pi)
            k_mag = 2 * np.pi / wavelength
            direction = [k_mag * np.cos(angle), k_mag * np.sin(angle)]
            phase = np.random.uniform(0, 2 * np.pi)
            
            if model_type == GerstnerWaveModel:
                # Artists usually want steepness to scale with amplitude
                steepness = np.clip(k_mag * amplitude * 1.5, 0.1, 0.8)
                models.append(GerstnerWaveModel(wavelength, amplitude, steepness, direction, phase))
            else:
                models.append(StokesWaveModel(wavelength, amplitude, direction, phase))
                
        return models

def evaluate_spectrum(U, V, wave_models, time=0.0):
    total_dx = np.zeros_like(U); total_dy = np.zeros_like(U); total_dz = np.zeros_like(V)
    total_Jxx = np.zeros_like(U); total_Jxz = np.zeros_like(U); total_Jzx = np.zeros_like(U); total_Jzz = np.zeros_like(U)
    for model in wave_models:
        (dx, dy, dz), (Jxx, Jxz, Jzx, Jzz) = model.evaluate(U, V, time)
        total_dx += dx; total_dy += dy; total_dz += dz
        total_Jxx += Jxx; total_Jxz += Jxz; total_Jzx += Jzx; total_Jzz += Jzz
    return (total_dx, total_dy, total_dz), (total_Jxx, total_Jxz, total_Jzx, total_Jzz)

def check_breaking_limit(target_res, domain_size, wave_models, time=0.0):
    u = np.linspace(0, domain_size, target_res); v = np.linspace(0, domain_size, target_res)
    U, V = np.meshgrid(u, v)
    _, (Jxx, Jxz, Jzx, Jzz) = evaluate_spectrum(U, V, wave_models, time)
    det = (1.0 + Jxx) * (1.0 + Jzz) - (Jxz * Jzx)
    return np.min(det)

def bake_eulerian_heightfield(target_res, domain_size, wave_models, time=0.0, max_iter=15, tol=1e-7, return_stats=False):
    target_u = np.linspace(0, domain_size, target_res); target_v = np.linspace(0, domain_size, target_res)
    X_target, Z_target = np.meshgrid(target_u, target_v)
    sorted_models = sorted(wave_models, key=lambda m: m.wavelength, reverse=True)
    U, V = X_target.copy(), Z_target.copy()
    num_bands = min(len(sorted_models), 4)
    wave_bands = np.array_split(sorted_models, num_bands)
    current_models = []; final_err = 0.0; total_iters = 0
    for band in wave_bands:
        current_models.extend(list(band))
        for i in range(max_iter):
            total_iters += 1
            (dx, dy, dz), (Jxx, Jxz, Jzx, Jzz) = evaluate_spectrum(U, V, current_models, time)
            Fx = U + dx - X_target; Fz = V + dz - Z_target
            final_err = np.max(np.abs(Fx) + np.abs(Fz))
            if final_err < tol and i > 2: break
            a, b, c, d = 1.0 + Jxx, Jxz, Jzx, 1.0 + Jzz
            det = a * d - b * c
            if np.any(det <= 0.01): raise ValueError("Ocean breaking detected in hierarchical band!")
            U -= (d * Fx - b * Fz) / det; V -= (-c * Fx + a * Fz) / det
    (dx, dy, dz), _ = evaluate_spectrum(U, V, wave_models, time)
    if return_stats: return X_target, Z_target, dy, final_err, total_iters
    return X_target, Z_target, dy
