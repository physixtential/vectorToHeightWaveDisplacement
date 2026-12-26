"""Repeating seas made of waves, and seas recovered from film (sea.npz of the Ocean from video project)."""

from dataclasses import dataclass
import numpy as np

G = 9.80665


@dataclass
class Sea:
    """height = sum of Re[waves exp(i (k.x - turn t))], x from the corner of the tile. Rows run along z, columns along x, usual FFT order."""

    waves: np.ndarray
    turn: np.ndarray  # radians a second
    size: float  # side of the tile in metres

    def k(self):
        n = self.waves.shape[0]
        k = 2 * np.pi * np.fft.fftfreq(n, self.size / n)
        return np.meshgrid(k, k)

    def at(self, t=0.0, chop=1.0):
        """push_x, lift, push_z at time t, sampled at pixel centres: chop 1 is what water does, more is a matter of taste."""
        n = self.waves.shape[0]
        kx, kz = self.k()
        k = np.maximum(np.hypot(kx, kz), 1e-12)
        half = 0.5 * self.size / n
        a = self.waves * np.exp(1j * ((kx + kz) * half - self.turn * t))
        f = lambda q: np.fft.ifft2(q).real * n * n
        return chop * f(1j * a * kx / k), f(a), chop * f(1j * a * kz / k)

    @property
    def wave_height(self):
        return float(4 * np.sqrt(0.5 * np.sum(np.abs(self.waves) ** 2)))


def wind_sea(
    size=200.0, n=512, wind=10.0, fetch=200e3, toward=0.0, spread=4.0, seed=1, shortest=None, depth=None, height=None
):
    """A random sea for a wind (m/s) that has blown over a fetch (m): the JONSWAP spectrum (Hasselmann et al. 1973). toward: degrees from +x to +z.
    height: scale the waves to this significant height. Without it the usual formula decides, which runs high over long fetches: 3.1 m for
    10 m/s over 200 km, where the energy measured in the same campaign means 2.3 m."""
    s = Sea(np.zeros((n, n), complex), np.zeros((n, n)), size)
    kx, kz = s.k()
    k = np.hypot(kx, kz)
    kk = np.maximum(k, 1e-9)
    shallow = np.tanh(np.minimum(k * depth, 50)) if depth else 1.0
    w = np.sqrt(G * kk * shallow)
    peak = 22 * (G * G / (wind * fetch)) ** (1 / 3)
    level = 0.076 * (wind**2 / (fetch * G)) ** 0.22
    b = np.where(w <= peak, 0.07, 0.09)
    e = (
        level
        * G
        * G
        / w**5
        * np.exp(-1.25 * (peak / w) ** 4)
        * 3.3 ** np.exp(-((w - peak) ** 2) / (2 * b * b * peak * peak))
    )  # power over angular frequency
    a = np.arctan2(kz, kx) - np.radians(toward)
    turn = np.linspace(-np.pi, np.pi, 721)[:-1]
    e = e * np.cos(a / 2) ** (2 * spread) / (np.mean(np.cos(turn / 2) ** (2 * spread)) * 2 * np.pi)
    slope = 0.5 * G / w * (shallow + (kk * depth * (1 - shallow**2) if depth else 0))
    power = 2 * e * slope / kk * (2 * np.pi / size) ** 2  # to power over kx, kz
    power[0, 0] = 0
    power[k > (2 * np.pi / shortest if shortest else 0.9 * np.pi * n / size)] = 0
    r = np.random.default_rng(seed)
    s.waves = np.sqrt(power / 2) * (r.normal(size=k.shape) + 1j * r.normal(size=k.shape))
    s.turn = np.where(k > 0, w, 0)
    if height:
        s.waves *= height / s.wave_height
    return s


def load_sea(path, whole=True):
    """A sea recovered from film. The waves in sea.npz are measured from the middle of the square."""
    d = np.load(path)
    s = Sea((d["whole"] if whole else d["waves"]).astype(complex), d["turn"].astype(float), float(d["size"]))
    kx, kz = s.k()
    s.waves = s.waves * np.exp(-1j * (kx + kz) * s.size / 2)
    return s
