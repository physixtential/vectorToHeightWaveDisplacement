import os
import sys
import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from oceanbaker import bake, sample, wind_sea, load_sea, Sea
from oceanbaker.__main__ import main, number_in, frames_of
import ocean_baker as old


def one_wave(n, steep, size=200.0, count=2):
    """A wave running along x: push, lift, and its height at any place, solved from the formula."""
    k = 2 * np.pi * count / size
    a = steep / k
    u = (np.arange(n) + 0.5) * size / n
    row = lambda q: np.tile(q, (8, 1))
    many = np.linspace(-size, 2 * size, 1_200_001)
    px, py = many - a * np.sin(k * many), a * np.cos(k * many)

    def true(x):
        best = np.full(len(x), -np.inf)
        cut = np.flatnonzero(np.diff(np.sign(np.diff(px)))) + 1
        parts = np.split(np.arange(len(px)), cut)  # each stretch runs one way
        for q in parts:
            if len(q) < 2:
                continue
            o = q if px[q[-1]] > px[q[0]] else q[::-1]
            inside = (x >= px[o[0]]) & (x <= px[o[-1]])
            best[inside] = np.maximum(best[inside], np.interp(x[inside], px[o], py[o]))
        return best

    return row(-a * np.sin(k * u)), row(a * np.cos(k * u)), np.zeros((8, n)), true, a


def test_steep_wave():
    """A wave at 90% of breaking, against its formula, and four times finer for every doubling squared."""
    misses = []
    for n in (64, 128):
        x, h, z, true, a = one_wave(n, 0.9)
        r = bake(x, h, z, 200.0, 512)
        at = (np.arange(512) + 0.5) * 200 / 512
        misses.append(np.abs(r.height[0] - true(at)).max() / a)
        assert r.sheets.max() == 1 and np.ptp(r.height, axis=0).max() < 1e-9
    assert misses[0] < 2e-4 and misses[1] < misses[0] / 8


def test_breaking_wave():
    """Past breaking there are three layers under the crest, and the top one is taken."""
    x, h, z, true, a = one_wave(256, 1.6)
    r = bake(x, h, z, 200.0, 1024)
    at = (np.arange(1024) + 0.5) * 200 / 1024
    miss = np.abs(r.height[0] - true(at)) / a
    assert set(np.unique(r.sheets)) == {1, 3} and 0.02 < r.folded < 0.5
    assert (
        np.quantile(miss, 0.98) < 1e-4 and np.median(miss) < 1e-6 and abs(r.squeeze.min() + 0.6) < 1e-3
    )  # at the top of the loop the water runs backwards: 1 - 1.6


def test_floats_sit_on_it():
    """Points of water carried along by the push lie on the baked map, not on the plain one."""
    s = wind_sea(100.0, 256, wind=12.0, shortest=2.0)
    x, h, z = s.at(3.0, 1.0)
    r = bake(x, h, z, s.size, 512)
    q = np.random.default_rng(0).uniform(0, s.size, (2, 20000))
    px, py, pz = q[0] + sample(x, *q, s.size), sample(h, *q, s.size), q[1] + sample(z, *q, s.size)
    off, plain = np.abs(sample(r.height, px, pz, s.size) - py), np.abs(sample(h, px, pz, s.size) - py)
    assert np.median(off) < 2e-3 * s.wave_height and np.median(plain) > 50 * np.median(off)
    # and the resting places lead back to where each pixel's water came from
    at = (np.arange(512) + 0.5) * s.size / 512
    X, Z = np.meshgrid(at, at)
    U, V = X + r.rest_x, Z + r.rest_z
    assert np.abs(U + sample(x, U, V, s.size) - X).max() < 1e-6 and np.abs(V + sample(z, U, V, s.size) - Z).max() < 1e-6


def test_water_is_kept():
    """The mean of the height map is the mean lift weighted by the area each piece of water covers."""
    s = wind_sea(100.0, 256, wind=10.0, shortest=2.0)
    x, h, z = s.at(0.0)
    r = bake(x, h, z, s.size, 512)
    assert r.folded == 0
    at = (np.arange(1024) + 0.5) * s.size / 1024
    X, Z = np.meshgrid(at, at)
    f = [sample(q, X, Z, s.size) for q in (x, h, z)]
    d = lambda q, axis: (np.roll(q, -1, axis) - np.roll(q, 1, axis)) / (2 * s.size / 1024)
    area = (1 + d(f[0], 1)) * (1 + d(f[2], 0)) - d(f[0], 0) * d(f[2], 1)
    assert abs(r.height.mean() - (f[1] * area).mean()) < 1e-4 * s.wave_height and abs(area.mean() - 1) < 1e-6


def test_repeats_and_rolls():
    s = wind_sea(80.0, 64, wind=14.0, shortest=4.0)
    x, h, z = s.at(1.0, 2.0)
    a = bake(x, h, z, s.size, 128)
    roll = lambda q, k: np.roll(q, (3 * k, 5 * k), (0, 1))
    b = bake(*[roll(q, 1) for q in (x, h, z)], s.size, 128)
    assert np.abs(roll(a.height, 2) - b.height).max() < 1e-6 * s.wave_height


def test_coarse_map_averages():
    s = wind_sea(100.0, 128, wind=10.0)
    x, h, z = s.at()
    fine, coarse = bake(x, h, z, s.size, 256), bake(x, h, z, s.size, 64, samples=4)
    assert np.abs(fine.height.reshape(64, 4, 64, 4).mean((1, 3)) - coarse.height).max() < 1e-12


def test_not_square():
    s = wind_sea(100.0, 128, wind=10.0, shortest=4.0)
    x, h, z = s.at()
    half = [np.concatenate([q, q], 0) for q in (x, h, z)]
    r = bake(*half, s.size, 128)
    one = bake(x, h, z, s.size, 128)
    assert (
        r.height.shape == (256, 128)
        and np.abs(r.height[:128] - one.height).max() < 1e-9
        and np.abs(r.height[128:] - one.height).max() < 1e-9
    )


def test_missing_channel():
    s = wind_sea(100.0, 64, wind=10.0)
    x, h, z = s.at()
    with pytest.raises(ValueError):
        bake(x, np.full_like(h, np.nan), z, s.size)


def test_wind_sea_height():
    """The waves carry the energy of the JONSWAP formula, integrated by hand (Goda's fit of its integral), and a height can be asked for."""
    wind, fetch, g = 10.0, 200e3, 9.80665
    peak = 22 * (g * g / (wind * fetch)) ** (1 / 3)
    level = 0.076 * (wind**2 / (fetch * g)) ** 0.22
    want = 4 * np.sqrt(level * g * g / peak**4 / 5 / (1 - 0.287 * np.log(3.3)))
    got = np.mean([wind_sea(800.0, 512, wind=wind, fetch=fetch, seed=k).wave_height for k in range(6)])
    assert abs(got / want - 1) < 0.04 and abs(wind_sea(100.0, 64, wind=9.0, height=1.5).wave_height - 1.5) < 1e-12


def test_film_sea(tmp_path):
    """sea.npz measures its waves from the middle of the square."""
    n = 32
    w, t = np.zeros((n, n), complex), np.zeros((n, n))
    w[0, 1], t[0, 1] = 0.7, 1.2
    np.savez(tmp_path / "sea.npz", waves=w, whole=w, turn=t, size=64.0)
    s = load_sea(tmp_path / "sea.npz")
    x, h, z = s.at(0.5)
    at = (np.arange(n) + 0.5) * 2 - 32
    assert (
        np.abs(h[3] - 0.7 * np.cos(2 * np.pi / 64 * at - 0.6)).max() < 1e-9
        and np.abs(x[3] + 0.7 * np.sin(2 * np.pi / 64 * at - 0.6)).max() < 1e-9
        and np.abs(z).max() < 1e-12
    )


def test_command_line(tmp_path, capsys):
    from oceanbaker import write_exr, read_exr

    s = wind_sea(100.0, 64, wind=10.0)
    for f in (7, 8):
        x, h, z = s.at(f / 24)
        write_exr(tmp_path / f"disp.{f:04d}.exr", {"R": x, "G": h, "B": z})
    main([str(tmp_path / "disp.$F4.exr"), "--size", "100", "--out", str(tmp_path / "h.$F4.exr"), "--rest"])
    y = read_exr(tmp_path / "h.0008.exr")["Y"]
    assert (
        np.abs(y - bake(x, h, z, 100.0).height).max() < 1e-5
        and (tmp_path / "h_rest.0008.exr").exists()
        and "nan" not in capsys.readouterr().out
    )
    main(["--wind", "8", "--frames", "1-2", "--resolution", "64", "--out", str(tmp_path / "w.####.exr")])
    assert (tmp_path / "w.0002.exr").exists()
    with pytest.raises(SystemExit):
        main([str(tmp_path / "none.$F4.exr"), "--size", "100"])
    assert (
        number_in("a.$F4.exr", 3) == "a.0003.exr"
        and number_in("a.%05d.exr", 3) == "a.00003.exr"
        and [n for n, _ in frames_of(str(tmp_path / "disp.####.exr"))] == [7, 8]
    )


def test_old_calls():
    """The March calls still work, and a Stokes wave now has the harmonics that theory gives it."""
    k = 2 * np.pi / 100
    X, Z, Y, miss, steps = old.bake_eulerian_heightfield(
        401, 100.0, [old.StokesWaveModel(100, 5, [0.1, 0])], return_stats=True
    )
    y = Y[0, :-1]
    c = np.fft.rfft(y) * 2 / len(y)
    ka = k * 5
    assert (
        miss < 1e-8
        and abs(abs(c[0]) / 2) < 1e-3
        and abs(c[2].real / (0.5 * ka * 5) - 1) < 0.12
        and abs(c[3].real / (0.375 * ka**2 * 5) - 1) < 0.2
    )
    storm = old.RayleighSpectrumSampler.sample(30, 5, 100, 3.0, seed=3)
    X, Z, Y = old.bake_eulerian_heightfield(128, 200.0, storm)
    assert np.isfinite(Y).all()
    folded = [old.GerstnerWaveModel(50, 8, 1.4, [1, 0])]
    assert old.check_breaking_limit(200, 200.0, folded) < 0
    old.bake_eulerian_heightfield(128, 200.0, folded)
    with pytest.raises(ValueError):
        old.bake_eulerian_heightfield(128, 200.0, folded, breaking="error")
