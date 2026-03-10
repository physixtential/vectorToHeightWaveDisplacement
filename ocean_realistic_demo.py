import numpy as np
import matplotlib.pyplot as plt
from ocean_baker import bake_eulerian_heightfield, evaluate_gerstner_with_jacobian
from PIL import Image

def generate_realistic_spectrum(num_waves=50, wind_dir=[1, 0]):
    """Generates a multi-scale spectrum mimicking a real sea state."""
    np.random.seed(123)
    waves = []
    wind_dir = np.array(wind_dir) / np.linalg.norm(wind_dir)
    
    # 1. Long Swells (Few, large, aligned with wind)
    for _ in range(5):
        wavelength = np.random.uniform(60, 120)
        amplitude = np.random.uniform(2.0, 4.0)
        steepness = 0.5 / 5.0 # Low steepness for swells
        angle_off = np.random.uniform(-0.1, 0.1) # Mostly aligned
        
        # Rotation matrix for angle_off
        c, s = np.cos(angle_off), np.sin(angle_off)
        rot = np.array([[c, -s], [s, c]])
        dir_vec = rot @ wind_dir
        k = 2 * np.pi / wavelength
        waves.append({
            'wavelength': wavelength, 'amplitude': amplitude, 
            'steepness': steepness, 'direction': dir_vec * k
        })

    # 2. Medium Wind Waves (Many, choppy, wider spread)
    for _ in range(15):
        wavelength = np.random.uniform(15, 40)
        amplitude = np.random.uniform(0.5, 1.5)
        steepness = 0.8 / 15.0 # Higher steepness
        angle_off = np.random.uniform(-0.5, 0.5)
        
        c, s = np.cos(angle_off), np.sin(angle_off)
        rot = np.array([[c, -s], [s, c]])
        dir_vec = rot @ wind_dir
        k = 2 * np.pi / wavelength
        waves.append({
            'wavelength': wavelength, 'amplitude': amplitude, 
            'steepness': steepness, 'direction': dir_vec * k
        })

    # 3. High-Frequency Chop (Capillary tail)
    for _ in range(30):
        wavelength = np.random.uniform(3, 10)
        amplitude = np.random.uniform(0.1, 0.3)
        steepness = 0.95 / 30.0 # High steepness (very choppy)
        angle_off = np.random.uniform(-1.2, 1.2) # Wide spread
        
        c, s = np.cos(angle_off), np.sin(angle_off)
        rot = np.array([[c, -s], [s, c]])
        dir_vec = rot @ wind_dir
        k = 2 * np.pi / wavelength
        waves.append({
            'wavelength': wavelength, 'amplitude': amplitude, 
            'steepness': steepness, 'direction': dir_vec * k
        })
        
    return waves

def run_high_res_demo():
    domain_size = 200.0
    res = 512 # High Resolution
    waves = generate_realistic_spectrum()
    
    print(f"Baking Realistic Spectrum (50 Waves) at {res}x{res}...")
    X, Z, Y = bake_eulerian_heightfield(res, domain_size, waves, max_iter=20)
    
    # Generate Lagrangian "Truth" for comparison (at lower res for wireframe)
    low_res = 80
    u = np.linspace(0, domain_size, low_res)
    v = np.linspace(0, domain_size, low_res)
    U, V = np.meshgrid(u, v)
    dx, dy, dz, _ = evaluate_gerstner_with_jacobian(U, V, waves)
    wx, wy, wz = U + dx, dy, V + dz

    # Visualization
    fig = plt.figure(figsize=(20, 10))
    fig.patch.set_facecolor('#02050a')

    # A. The Lagrangian Input (Wireframe)
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.plot_wireframe(wx, wz, wy, color='#00d9ff', linewidth=0.3, alpha=0.5)
    ax1.set_facecolor('#02050a')
    ax1.set_zlim(-10, 10)
    ax1.set_title("1. Lagrangian Input (Multi-Scale Vector Displacement)", color='white', fontsize=16)
    ax1.axis('off')

    # B. The Baked Eulerian Heightfield (Smooth Surface)
    ax2 = fig.add_subplot(122, projection='3d')
    surf = ax2.plot_surface(X, Z, Y, cmap='ocean', antialiased=True, shade=True, rcount=res, ccount=res)
    ax2.set_facecolor('#02050a')
    ax2.set_zlim(-10, 10)
    ax2.set_title("2. Baked Eulerian Result (Renderer-Ready High-Res Heightfield)", color='white', fontsize=16)
    ax2.axis('off')
    
    # Set camera angle
    for ax in [ax1, ax2]:
        ax.view_init(elev=35, azim=-45)

    plt.tight_layout()
    plt.savefig('ocean_realistic_comparison.png', dpi=200, facecolor=fig.get_facecolor())
    print("High-Res Realistic Comparison saved to 'ocean_realistic_comparison.png'.")

    # Export a 32-bit TIFF for Pipeline validation
    hf_32 = Y.astype(np.float32)
    img = Image.fromarray(hf_32, mode='F')
    img.save("ocean_final_displacement_32f.tiff")
    print("Exported Production 32-bit TIFF: ocean_final_displacement_32f.tiff")

if __name__ == "__main__":
    run_high_res_demo()
