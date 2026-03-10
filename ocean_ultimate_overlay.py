import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from ocean_baker import evaluate_gerstner_with_jacobian, bake_eulerian_heightfield

def create_ultimate_overlay():
    # Simulation Parameters (Optimized for speed)
    domain_size = 60.0
    res_eulerian = 400   # Ultra-high res for a perfectly smooth curve
    res_lagrangian = 50  # Visible particle density
    fps = 20
    duration = 3.0       # Reduced duration
    n_frames = int(fps * duration)
    
    # Spectrum: Safe Waves (S1+S2 < 1.0)
    waves = [
        {'wavelength': 40.0, 'amplitude': 3.5, 'steepness': 0.4, 'direction': [2*np.pi/40.0, 0.0]},
        {'wavelength': 10.0, 'amplitude': 0.6, 'steepness': 0.3, 'direction': [2*np.pi/10.0, 0.0]}
    ]
    
    fig = plt.figure(figsize=(16, 10))
    fig.patch.set_facecolor('#010409')
    
    # Top: Large 1D Profile Overlay
    ax1 = fig.add_subplot(211)
    # Bottom: Large 3D Surface Overlay
    ax2 = fig.add_subplot(212, projection='3d')
    
    u_lag = np.linspace(0, domain_size, res_lagrangian)
    v_lag = np.linspace(0, domain_size, res_lagrangian)
    U_lag, V_lag = np.meshgrid(u_lag, v_lag)
    
    print(f"Generating Optimized Overlay Animation ({n_frames} frames)...")
    
    def update(frame):
        time = frame / fps
        ax1.clear()
        ax2.clear()
        
        # 1. BAKE EULERIAN HEIGHTFIELD
        X_e, Z_e, Y_e = bake_eulerian_heightfield(res_eulerian, domain_size, waves, time=time, max_iter=30, tol=1e-8)
        
        # 2. EVALUATE LAGRANGIAN PARTICLES
        dx, dy, dz, _ = evaluate_gerstner_with_jacobian(U_lag, V_lag, waves, time=time)
        wx, wy, wz = U_lag + dx, dy, V_lag + dz
        
        # --- 1D PROFILE OVERLAY ---
        mid_e = res_eulerian // 2
        mid_l = res_lagrangian // 2
        
        ax1.plot(X_e[mid_e, :], Y_e[mid_e, :], color='#00f0ff', linewidth=3, label="Eulerian Heightfield (Result)", zorder=2)
        ax1.scatter(wx[mid_l, :], wy[mid_l, :], color='white', s=40, edgecolors='black', linewidth=0.5, alpha=1.0, label="Lagrangian Particles (Truth)", zorder=3)
        
        ax1.set_ylim(-6, 7)
        ax1.set_facecolor('#010409')
        ax1.set_title("1. Profile Overlay: Particles Bunching at Heightfield Crests", color='white', fontsize=16, pad=15)
        ax1.legend(loc='upper right', frameon=False, labelcolor='white', fontsize=10)
        ax1.grid(True, color='#21262d', alpha=0.3)
        ax1.tick_params(colors='#8b949e')

        # --- 3D SURFACE OVERLAY ---
        ax2.plot_surface(X_e, Z_e, Y_e, cmap='ocean', alpha=0.5, antialiased=True, rstride=3, cstride=3)
        ax2.plot_wireframe(wx, wz, wy, color='white', linewidth=0.3, alpha=0.4)
        
        ax2.set_facecolor('#010409')
        ax2.set_zlim(-6, 6)
        ax2.axis('off')
        ax2.view_init(elev=25, azim=-45)
        ax2.set_title("2. 3D Overlay: Lagrangian Wireframe on Eulerian Surface", color='white', fontsize=16, pad=10)
        
        fig.tight_layout()
        return fig,

    ani = animation.FuncAnimation(fig, update, frames=n_frames, blit=False)
    ani.save('ocean_ultimate_overlay.gif', writer='pillow', fps=fps)
    print("Overlay animation saved.")

if __name__ == "__main__":
    create_ultimate_overlay()
