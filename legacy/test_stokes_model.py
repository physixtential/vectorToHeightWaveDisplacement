import numpy as np
from ocean_baker import StokesWaveModel, bake_eulerian_heightfield

def test_stokes_sharpening():
    domain_size = 60.0
    res = 128
    
    # 1. Stokes Wave (L=40, A=3.0)
    # The 2nd order harmonic should make the peaks sharper than a pure sine wave.
    stokes = [StokesWaveModel(wavelength=40.0, amplitude=3.0, direction=[2*np.pi/40.0, 0.0])]
    
    print("Testing Stokes Hierarchical Bake...")
    X, Z, Y, err, iters = bake_eulerian_heightfield(res, domain_size, stokes, return_stats=True)
    
    print(f"Convergence: {iters} iterations, L-inf Error: {err:.2e}")
    
    # Peak height check
    # 1st order = 3.0, 2nd order = 0.5 * k * A^2 = 0.5 * (2pi/40) * 9 = 0.706
    # Total Peak should be ~3.706
    max_h = np.max(Y)
    expected_peak = 3.0 + 0.5 * (2*np.pi/40.0) * (3.0**2)
    print(f"Measured Peak: {max_h:.4f}, Expected: {expected_peak:.4f}")
    
    assert abs(max_h - expected_peak) < 0.05, "Stokes peak height mismatch!"
    assert err < 1e-7, "Stokes Jacobian precision error!"
    print("SUCCESS: Stokes model validated.")

if __name__ == "__main__":
    test_stokes_sharpening()
