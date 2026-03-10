import numpy as np
from ocean_baker import RayleighSpectrumSampler, GerstnerWaveModel, bake_eulerian_heightfield

def test_rayleigh_statistics():
    num_waves = 100
    significant_height = 4.0 # meters
    
    print(f"Sampling {num_waves} waves from Rayleigh distribution (Hs={significant_height}m)...")
    models = RayleighSpectrumSampler.sample(
        num_waves=num_waves, 
        min_wl=5.0, 
        max_wl=100.0, 
        significant_height=significant_height,
        seed=42
    )
    
    # Verify Total Variance
    # Hs = 4 * sigma_surface
    # sigma_surface^2 = sum(amplitude_i^2 / 2)
    sum_amp_sq_half = sum(m.amplitude**2 for m in models) / 2.0
    measured_hs = 4.0 * np.sqrt(sum_amp_sq_half)
    
    print(f"Target Hs: {significant_height:.4f}m")
    print(f"Measured Hs (from samples): {measured_hs:.4f}m")
    
    # Statistical tolerance (10% due to finite sampling)
    assert abs(measured_hs - significant_height) < 0.5
    
    # Verify Baker can handle this many waves
    print("Testing Hierarchical Bake with 100 Stochastic Waves...")
    X, Z, Y, err, iters = bake_eulerian_heightfield(
        target_res=128, domain_size=100.0, wave_models=models, return_stats=True
    )
    
    print(f"Convergence: {iters} iterations, L-inf Error: {err:.2e}")
    assert err < 1e-6
    print("SUCCESS: Rayleigh sampling and bake validated.")

if __name__ == "__main__":
    test_rayleigh_statistics()
