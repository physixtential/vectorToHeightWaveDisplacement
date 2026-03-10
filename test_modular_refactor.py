import numpy as np
from ocean_baker import GerstnerWaveModel, bake_eulerian_heightfield

def test_modular_gerstner():
    domain_size = 60.0
    res = 128
    
    # 1. Instantiate Models
    waves = [
        GerstnerWaveModel(wavelength=40.0, amplitude=3.0, steepness=0.5, direction=[2*np.pi/40.0, 0.0]),
        GerstnerWaveModel(wavelength=15.0, amplitude=0.8, steepness=0.4, direction=[0.0, 2*np.pi/15.0])
    ]
    
    print("Testing Modular Gerstner Hierarchical Bake...")
    X, Z, Y, err, iters = bake_eulerian_heightfield(res, domain_size, waves, return_stats=True)
    
    print(f"Convergence: {iters} iterations, L-inf Error: {err:.2e}")
    
    assert err < 1e-7, "Modular refactor lost precision!"
    assert Y.shape == (res, res), "Incorrect output shape"
    print("SUCCESS: Modular Gerstner model validated.")

if __name__ == "__main__":
    test_modular_gerstner()
