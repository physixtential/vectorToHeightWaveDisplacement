import numpy as np

def evaluate_gerstner_with_jacobian(U, V, waves, time=0.0):
    """
    Computes Lagrangian displacement (dx, dy, dz) AND the Jacobian matrix J_D.
    """
    dx = np.zeros_like(U)
    dy = np.zeros_like(U)
    dz = np.zeros_like(V)
    
    Jxx = np.zeros_like(U)
    Jxz = np.zeros_like(U)
    Jzx = np.zeros_like(U)
    Jzz = np.zeros_like(U)
    
    for w in waves:
        k_vec = np.array(w['direction'])
        k_mag = np.linalg.norm(k_vec)
        if k_mag == 0: continue
        
        g = 9.81
        w_freq = np.sqrt(g * k_mag)
        A = w['amplitude']
        S = w.get('steepness', 0.0)
        
        k_hat = k_vec / k_mag
        phase = (U * k_vec[0] + V * k_vec[1]) - w_freq * time + w.get('phase', 0.0)
        
        sin_p = np.sin(phase)
        cos_p = np.cos(phase)
        
        chop = S / k_mag
        dx -= k_hat[0] * chop * sin_p
        dz -= k_hat[1] * chop * sin_p
        dy += A * cos_p
        
        common = - S * cos_p
        Jxx += common * k_hat[0] * k_hat[0]
        Jxz += common * k_hat[0] * k_hat[1]
        Jzx += common * k_hat[1] * k_hat[0]
        Jzz += common * k_hat[1] * k_hat[1]
        
    return dx, dy, dz, (Jxx, Jxz, Jzx, Jzz)

def check_breaking_limit(target_res, domain_size, waves, time=0.0):
    """
    Validates if the provided ocean spectrum will result in breaking waves.
    Returns the minimum Jacobian determinant found across the grid.
    """
    u = np.linspace(0, domain_size, target_res)
    v = np.linspace(0, domain_size, target_res)
    U, V = np.meshgrid(u, v)
    _, _, _, (Jxx, Jxz, Jzx, Jzz) = evaluate_gerstner_with_jacobian(U, V, waves, time)
    
    # Det(I + J_D)
    det = (1.0 + Jxx) * (1.0 + Jzz) - (Jxz * Jzx)
    return np.min(det)

def bake_eulerian_heightfield(target_res, domain_size, waves, time=0.0, max_iter=15, tol=1e-7, return_stats=False):
    """
    Hierarchical Newton-Raphson Baker.
    Solves waves in order of wavelength to maintain local alignment.
    """
    target_u = np.linspace(0, domain_size, target_res)
    target_v = np.linspace(0, domain_size, target_res)
    X_target, Z_target = np.meshgrid(target_u, target_v)
    
    # Sort waves by wavelength (Descending)
    sorted_waves = sorted(waves, key=lambda w: w.get('wavelength', 1e10), reverse=True)
    
    # Initial guess
    U, V = X_target.copy(), Z_target.copy()
    
    # Hierarchical Approach: Iteratively add frequency bands
    num_bands = min(len(sorted_waves), 4)
    wave_bands = np.array_split(sorted_waves, num_bands)
    
    current_waves = []
    final_err = 0.0
    total_iters = 0
    
    for band in wave_bands:
        current_waves.extend(band.tolist())
        
        for i in range(max_iter):
            total_iters += 1
            dx, dy, dz, (Jxx, Jxz, Jzx, Jzz) = evaluate_gerstner_with_jacobian(U, V, current_waves, time)
            Fx = U + dx - X_target
            Fz = V + dz - Z_target
            
            final_err = np.max(np.abs(Fx) + np.abs(Fz))
            if final_err < tol and i > 2:
                break
                
            a, b = 1.0 + Jxx, Jxz
            c, d = Jzx, 1.0 + Jzz
            det = a * d - b * c
            
            if np.any(det <= 0.01):
                raise ValueError("Ocean breaking detected in hierarchical band!")
            
            U -= (d * Fx - b * Fz) / det
            V -= (-c * Fx + a * Fz) / det

    # Final height evaluation for ALL waves
    _, baked_y, _, _ = evaluate_gerstner_with_jacobian(U, V, waves, time)
    
    if return_stats:
        return X_target, Z_target, baked_y, final_err, total_iters
    return X_target, Z_target, baked_y
