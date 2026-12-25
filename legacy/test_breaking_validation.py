import numpy as np
from ocean_baker import bake_eulerian_heightfield

def test_breaking_logic():
    domain_size = 60.0
    res = 128
    
    # CASE 1: BREAKING WAVES (Should raise ValueError)
    # S1=0.8, S2=0.7 => Sum is 1.5 (Greater than 1.0)
    breaking_waves = [
        {'wavelength': 40.0, 'amplitude': 3.5, 'steepness': 0.8, 'direction': [2*np.pi/40.0, 0.0]},
        {'wavelength': 10.0, 'amplitude': 0.6, 'steepness': 0.7, 'direction': [2*np.pi/10.0, 0.0]}
    ]
    
    print("Testing Breaking Wave Rejection...")
    try:
        bake_eulerian_heightfield(res, domain_size, breaking_waves)
        print("FAILED: Did not reject breaking waves!")
    except ValueError as e:
        print(f"SUCCESS: Rejected breaking waves with error: {e}")

    # CASE 2: SAFE WAVES (Should pass and be noise-free)
    # S1=0.4, S2=0.3 => Sum is 0.7 (Less than 1.0)
    safe_waves = [
        {'wavelength': 40.0, 'amplitude': 3.5, 'steepness': 0.4, 'direction': [2*np.pi/40.0, 0.0]},
        {'wavelength': 10.0, 'amplitude': 0.6, 'steepness': 0.3, 'direction': [2*np.pi/10.0, 0.0]}
    ]
    
    print("\nTesting Safe Wave Acceptance...")
    try:
        X, Z, Y, err, iters = bake_eulerian_heightfield(res, domain_size, safe_waves, return_stats=True)
        print(f"SUCCESS: Safe waves converged in {iters} iterations.")
        print(f"Final L-inf Error: {err:.2e}")
        assert err < 1e-6
    except Exception as e:
        print(f"FAILED: Rejected safe waves! {e}")

if __name__ == "__main__":
    test_breaking_logic()
