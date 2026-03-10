import numpy as np
from ocean_baker import bake_eulerian_heightfield, evaluate_gerstner_with_jacobian

def test_alignment_accuracy(name, waves, domain_size=60.0, res=128):
    print(f"\n--- Alignment Test: {name} ---")
    
    # 1. Bake the heightfield and get the convergence stats
    # We modify the baker locally to also return the found rest coordinates U, V
    # (I'll update the core ocean_baker.py next to always allow returning U, V for debugging)
    X_target, Z_target, Y_baked, err, iters = bake_eulerian_heightfield(
        res, domain_size, waves, return_stats=True, max_iter=30
    )
    
    print(f"Convergence: {iters} iterations, L-inf Error: {err:.2e}")
    
    if err > 1e-4:
        print(f"FAILED: Significant misalignment detected in '{name}'!")
        return False
    else:
        print(f"SUCCESS: Perfect alignment in '{name}'.")
        return True

if __name__ == "__main__":
    # Test 1: Simple Swell (Expected to Pass)
    swell = [{'wavelength': 40.0, 'amplitude': 3.5, 'steepness': 0.5, 'direction': [2*np.pi/40.0, 0.0]}]
    test_alignment_accuracy("Simple Swell", swell)
    
    # Test 2: Safe Turbulent Chop
    # Reduce steepness to be < 1.0 total
    chop = [
        {'wavelength': 15.0, 'amplitude': 0.8, 'steepness': 0.3, 'direction': [2*np.pi/15.0, 0.0]},
        {'wavelength': 8.0,  'amplitude': 0.5, 'steepness': 0.3, 'direction': [0.0, 2*np.pi/8.0]},
        {'wavelength': 5.0,  'amplitude': 0.3, 'steepness': 0.2, 'direction': [-2*np.pi/5.0, 2*np.pi/5.0]}
    ]
    test_alignment_accuracy("Safe Turbulent Chop", chop)
    
    # Test 3: Safe Cross Sea
    cross = [
        {'wavelength': 60.0, 'amplitude': 3.0, 'steepness': 0.4, 'direction': [2*np.pi/60.0, 0.0]},
        {'wavelength': 30.0, 'amplitude': 1.5, 'steepness': 0.4, 'direction': [0.0, 2*np.pi/30.0]}
    ]
    test_alignment_accuracy("Safe Cross Sea", cross)
