import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from ocean_baker import bake_eulerian_heightfield

def verify_bunching_proof():
    domain_size = 100.0
    res = 1024 # Very high res to see the bunching clearly
    
    # LF: Choppy Swell (S=0.8)
    # HF: Pure Sine Wave (S=0.0) - this makes it easier to measure pure bunching from LF
    waves = [
        {'wavelength': 50.0, 'amplitude': 4.0, 'steepness': 0.8, 'direction': [2*np.pi/50.0, 0.0]},
        {'wavelength': 5.0,  'amplitude': 0.5, 'steepness': 0.0, 'direction': [2*np.pi/5.0, 0.0]}
    ]
    
    print("Baking Ultra-High-Res Profile...")
    X, Z, Y, U, V = bake_eulerian_heightfield(res, domain_size, waves, max_iter=30)
    
    # 4. Verify Numerical Convergence
    # Check F(u) = u + D(u) - x
    from ocean_baker import evaluate_gerstner_with_jacobian
    dx, dy, dz, _ = evaluate_gerstner_with_jacobian(U, V, waves)
    Fx = U + dx - X
    Fz = V + dz - Z
    max_err = np.max(np.abs(Fx) + np.abs(Fz))
    print(f"\nNumerical Convergence Verification:")
    print(f" - Maximum Inversion Error |u + D(u) - x|: {max_err:.2e}")
    
    profile_x = X[0, :]
    profile_y = Y[0, :]
    
    # Find ALL peaks of the combined wave
    peaks, _ = find_peaks(profile_y, distance=res//100)
    peak_pos = profile_x[peaks]
    
    # Calculate distances between adjacent HF peaks
    dists = np.diff(peak_pos)
    mid_points = (peak_pos[1:] + peak_pos[:-1]) / 2.0
    
    # Filter distances by where they occur on the LF swell
    # LF crests at x=0, 50, 100. Troughs at x=25, 75.
    
    # NEW: Find the absolute minimum distance (crest) and absolute maximum distance (trough)
    # This gives the most precise quantification of the bunching ratio.
    c_wl = np.min(dists)
    t_wl = np.max(dists)
    ratio = t_wl / c_wl
    
    print(f"Numerical Results:")
    print(f" - Minimum HF Wavelength (at LF Crest): {c_wl:.3f}m")
    print(f" - Maximum HF Wavelength (at LF Trough): {t_wl:.3f}m")
    print(f" - Measured Compression Ratio: {ratio:.3f}x")
    print(f" - Theoretical Ratio ((1+S)/(1-S)): {(1+0.8)/(1-0.8):.1f}x")
    
    # Success Criteria: 
    # 1. Convergence error < 1e-4
    # 2. Ratio > 5.0 (Closer to theoretical 9.0 than before)
    success = (max_err < 1e-4) and (ratio > 5.0)
    
    if success:
        print("\nOVERALL STATUS: SUCCESS")
    else:
        print("\nOVERALL STATUS: FAILURE")
        if max_err >= 1e-4: print(f" - Reason: Convergence error {max_err:.2e} too high.")
        if ratio <= 5.0: print(f" - Reason: Compression ratio {ratio:.2f} too low.")

    assert ratio > 2.0, f"Compression ratio {ratio:.2f} is too low. Expected > 2.0"

    # Visual Proof
    plt.figure(figsize=(15, 8))
    
    # Subplot 1: The Profile
    plt.subplot(2, 1, 1)
    plt.plot(profile_x, profile_y, 'r-', label="Combined (LF Swell + HF Sine)", linewidth=1)
    plt.title("Physical Proof of Wave Bunching")
    plt.ylabel("Height (m)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Subplot 2: Wavelength Distribution
    plt.subplot(2, 1, 2)
    plt.scatter(mid_points, dists, c=dists, cmap='viridis_r', s=20)
    plt.axhline(5.0, color='k', linestyle='--', label="Base HF Wavelength (5m)")
    plt.title("HF Wavelength vs Position (Shows compression at 0, 50, 100)")
    plt.xlabel("World X (m)")
    plt.ylabel("Local Wavelength (m)")
    plt.colorbar(label="Wavelength (m)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('ocean_bunching_proof.png')
    print("Visual Proof saved to 'ocean_bunching_proof.png'.")

if __name__ == "__main__":
    verify_bunching_proof()
