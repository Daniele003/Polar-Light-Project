import torch
import random
import pandas as pd
import pyvista as pv
import imageio
import numpy as np
import time
from scipy.integrate import quad

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Constants
boltzmann = lambda E, A, T: A * torch.exp(-E / (kB * T))
kB = 8.617 * 10**(-5)  # Boltzmann constant [eV/K]
t_step = 0.005
K = 1
N = 20
K0 = 2 * 1e-5   # Base heat diffusion coefficient
T0 = 300        # Reference temperature [K]
A = 1            # Cell's surface area [m^2]
E_O_g = 0
E_N1_g = 0
E_N2_g = 0
E_O_1 = 1.97
E_N1_1 = 1.89
E_N2_1 = 1.63
E_O_2 = 2.22
E_N1_2 = 2.38
E_N2_2 = 3.17
N_O = 1e11
N_N1 = 1e11
N_N2 = 5e12
D, H, W = N, N, N

# Initialize tensors
energy = torch.normal(mean=2e14, std=2e12, size=(D, H, W), device=device, dtype=torch.float64)
temperature = torch.normal(mean=1000,  std=20, size=(D, H, W), device=device, dtype=torch.float64)
N2_g = torch.ones((D, H, W), device=device, dtype=torch.float64) * 5e15
N1_g = torch.ones((D, H, W), device=device, dtype=torch.float64) * 1e11
O_g = torch.ones((D, H, W), device=device, dtype=torch.float64) * 1e11
N2_1 = torch.zeros((D, H, W), device=device, dtype=torch.float64)
N1_1 = torch.zeros((D, H, W), device=device, dtype=torch.float64)
O_1 = torch.zeros((D, H, W), device=device, dtype=torch.float64)
N2_2 = torch.zeros((D, H, W), device=device, dtype=torch.float64)
N1_2 = torch.zeros((D, H, W), device=device, dtype=torch.float64)
O_2 = torch.zeros((D, H, W), device=device, dtype=torch.float64)
ph_N2_g = torch.zeros((D, H, W), device=device, dtype = torch.int64)
ph_N2_1 = torch.zeros((D, H, W), device=device, dtype = torch.int64)
ph_N2_2 = torch.zeros((D, H, W), device=device, dtype = torch.int64)
ph_N1_g = torch.zeros((D, H, W), device=device, dtype = torch.int64)
ph_N1_1 = torch.zeros((D, H, W), device=device, dtype = torch.int64)
ph_N1_2 = torch.zeros((D, H, W), device=device, dtype = torch.int64)
ph_O_g = torch.zeros((D, H, W), device=device, dtype = torch.int64)
ph_O_1 = torch.zeros((D, H, W), device=device, dtype = torch.int64)
ph_O_2 = torch.zeros((D, H, W), device=device, dtype = torch.int64)
radiative_energy = torch.zeros((D, H, W), device=device, dtype=torch.float64)
is_source = torch.zeros((D, H, W), device=device, dtype=torch.float64)
has_particle = torch.zeros((D, H, W), device=device, dtype=torch.float64)

# Set random source cells
for _ in range(N//2):
    x, y = random.randint(0, N-1), random.randint(0, N-1)
    is_source[x, y, N-1] = 1.0

# Vectorized excitation
def excitation(energy, temperature, is_source, has_particle, O_g, O_1, O_2):
    p = 0.7
    random_probs = torch.rand_like(is_source, device=device)
    mask = (is_source == 1.0) & (random_probs <= p)
    energy[mask] += 5e13
    has_particle[mask] = 1.0
    temperature[mask] = ((2 * energy[mask]) / (3 * kB)) / 1e15
    # Make sure the mask is applied correctly, and S_O is correctly scaled.
        
    S_O = N_O / (kB * temperature[mask])
    S_N1 = N_N1 / (kB * temperature[mask])
    S_N2 = N_N2 / (kB * temperature[mask])

    # Calculate the contributions to each energy level
    exp_E_O_g = torch.exp(-E_O_g / (kB * temperature[mask]))
    exp_E_O_1 = torch.exp(-E_O_1 / (kB * temperature[mask]))
    exp_E_O_2 = torch.exp(-E_O_2 / (kB * temperature[mask]))
    exp_E_N1_g = torch.exp(-E_N1_g / (kB * temperature[mask]))
    exp_E_N1_1 = torch.exp(-E_N1_1 / (kB * temperature[mask]))
    exp_E_N1_2 = torch.exp(-E_N1_2 / (kB * temperature[mask]))
    exp_E_N2_g = torch.exp(-E_N2_g / (kB * temperature[mask]))
    exp_E_N2_1 = torch.exp(-E_N2_1 / (kB * temperature[mask]))
    exp_E_N2_2 = torch.exp(-E_N2_2 / (kB * temperature[mask]))

    # Update the contributions for O_g, O_1, and O_2
    O_g[mask] = S_O * (exp_E_O_g - exp_E_O_1)
    O_1[mask] = S_O * (exp_E_O_1 - exp_E_O_2)
    O_2[mask] = S_O * exp_E_O_2
    N1_g[mask] = S_N1 * (exp_E_N1_g - exp_E_N1_1)
    N1_1[mask] = S_N1 * (exp_E_N1_1 - exp_E_N1_2)
    N1_2[mask] = S_N1 * exp_E_N1_2
    N2_g[mask] = S_N2 * (exp_E_N2_g - exp_E_N2_1)
    N2_1[mask] = S_N2 * (exp_E_N2_1 - exp_E_N2_2)
    N2_2[mask] = S_N2 * exp_E_N2_2

    """# Print intermediate values to verify the contributions
    print("Sum of O_g:", torch.sum(O_g))
    print("Sum of O_1:", torch.sum(O_1))
    print("Sum of O_2:", torch.sum(O_2))"""

    # Normalize contributions if needed to match N_O
    """# Calculate total sum of particles across all energy levels
    total_particles = torch.sum(O_g + O_1 + O_2)"""

    """# Print the total particles before normalization
    print("Total particles before normalization:", total_particles)

    # Before applying normalization, print out the sums for each energy level
    print("Sum of O_g before normalization:", O_g[mask].sum())
    print("Sum of O_1 before normalization:", O_1[mask].sum())
    print("Sum of O_2 before normalization:", O_2[mask].sum())"""

    # Step 1: Compute the sum of O_g, O_1, and O_2 for the masked cells
    # Calculate the current sum of O_g, O_1, and O_2 for each masked cell
    current_sum_O = O_g[mask] + O_1[mask] + O_2[mask]
    current_sum_N1 = N1_g[mask] + N1_1[mask] + N1_2[mask]
    current_sum_N2 = N2_g[mask] + N2_1[mask] + N2_2[mask]

    # Determine the scaling factor to reach the target of 1e11 for each masked cell
    scaling_factor_O = 1e11 / current_sum_O
    scaling_factor_N1 = 1e11 / current_sum_N1
    scaling_factor_N2 = 5e15 / current_sum_N2

    # Apply the scaling factor to O_g, O_1, and O_2 for the masked elements
    O_g[mask] *= scaling_factor_O
    O_1[mask] *= scaling_factor_O
    O_2[mask] *= scaling_factor_O
    N1_g[mask] *= scaling_factor_N1
    N1_1[mask] *= scaling_factor_N1
    N1_2[mask] *= scaling_factor_N1
    N2_g[mask] *= scaling_factor_N2
    N2_1[mask] *= scaling_factor_N2
    N2_2[mask] *= scaling_factor_N2

    # Verify that the sum is close to 1e11 for each masked element
    for i, total in enumerate(O_g[mask] + O_1[mask] + O_2[mask]):
        print(f"Sum for cell {i}: {total.item()}")
        assert torch.isclose(total, torch.tensor(1e11, dtype=torch.float64)), f"Sum mismatch at cell {i}: {total.item()}"

    print(O_g[mask], O_1[mask], O_2[mask], N1_g[mask], N1_1[mask], N1_2[mask], N2_g[mask], N1_1[mask], N1_2[mask])
    time.sleep(180)

    """# Debugging print to track energy values
    print(f"Excitation step: max energy = {energy.max()}, min energy = {energy.min()}")"""

    """# Clamp the energy values to prevent them from becoming too large
    energy = torch.clamp(energy, min=0, max=1e18)  # Prevent overflow
    print(f"Post-clamp energy: max energy = {energy.max()}, min energy = {energy.min()}")"""

# Vectorized emission
def emission(energy, temperature, radiative_energy, t_step=0.005, m=1):
    t = torch.tensor(t_step, device=device)

    # Create a mask for cells where energy exceeds threshold
    mask = energy > 1e14

    # Compute radiative energy using the formula with clamping
    exp_term = torch.exp(-m * t)
    radiative_energy[mask] = energy[mask] * (1 - exp_term)

    # Ensure radiative energy does not exceed the available energy
    radiative_energy[mask] = torch.minimum(radiative_energy[mask], energy[mask])

    # Ensure no negative or NaN values in radiative energy
    if torch.any(torch.isnan(radiative_energy)):
        print("Warning: NaN detected in radiative_energy")

    # Update the energy after emission
    energy[mask] -= radiative_energy[mask]

    # Ensure no NaNs in energy after subtraction
    if torch.any(torch.isnan(energy)):
        print("Warning: NaN detected in energy after emission")
        
    """# Clamp the energy values to prevent them from becoming too large or too small
    energy = torch.clamp(energy, min=0, max=1e18)  # Prevent overflow
    print(f"Post-clamp energy: max energy = {energy.max()}, min energy = {energy.min()}")"""

    # Update the temperatures based on the remaining energy
    temperature[mask] = ((2 * energy[mask]) / (3 * kB)) / 1e15
    
    S_O = N_O /(kB * temperature[mask])
    G_part_O = quad(boltzmann, E_O_g, E_O_1, args=(S_O, temperature[mask]))
    L_part_O = quad(boltzmann, E_O_1, E_O_2, args=(S_O, temperature[mask]))
    H_part_O = quad(boltzmann, E_O_2, torch.inf, args=(S_O, temperature[mask]))
    S_N1 = N_N1 /(kB * temperature[mask])
    G_part_N1 = quad(boltzmann, E_N1_g, E_N1_1, args=(S_N1, temperature[mask]))
    L_part_N1 = quad(boltzmann, E_N1_1, E_N1_2, args=(S_N1, temperature[mask]))
    H_part_N1 = quad(boltzmann, E_N1_2, torch.inf, args=(S_N1, temperature[mask]))
    S_N2 = N_N2 /(kB * temperature[mask])
    G_part_N2 = quad(boltzmann, E_N2_g, E_N2_1, args=(S_N2, temperature[mask]))
    L_part_N2 = quad(boltzmann, E_N2_1, E_N2_2, args=(S_N2, temperature[mask]))
    H_part_N2 = quad(boltzmann, E_N2_2, torch.inf, args=(S_N2, temperature[mask]))
    O_g[mask] = G_part_O
    O_1[mask] = L_part_O
    O_2[mask] = H_part_O
    N1_g[mask] = G_part_N1
    N1_1[mask] = L_part_N1
    N1_2[mask] = H_part_N1
    N2_g[mask] = G_part_N2
    N2_1[mask] = L_part_N2
    N2_2[mask] = H_part_N2

    # Check for NaNs in temperature
    if torch.any(torch.isnan(temperature)):
        print("Warning: NaN detected in temperature")

def get_neighbors(z, y, x):
    neighbors = {}
    
    # Get the neighbors (in the +z, -z, +y, -y, +x, -x directions)
    if z > 0:
        neighbors['z-1'] = has_particle[z - 1, y, x]
    if z < D - 1:
        neighbors['z+1'] = has_particle[z + 1, y, x]
    if y > 0:
        neighbors['y-1'] = has_particle[z, y - 1, x]
    if y < H - 1:
        neighbors['y+1'] = has_particle[z, y + 1, x]
    if x > 0:
        neighbors['x-1'] = has_particle[z, y, x - 1]
    if x < W - 1:
        neighbors['x+1'] = has_particle[z, y, x + 1]

    return neighbors

def diffusion(energy, temperature, has_particle, D, H, W, t_step=0.005, K0=2e-5, T0=300, A=1, kB=8.617e-5):
    # Iterate through each cell in the grid (avoid boundary issues)
    index = torch.nonzero(has_particle, as_tuple=False)
    for z, y, x in index:
        # The current cell's temperature and energy
                    cell_T = temperature[z, y, x]
                    cell_E = energy[z, y, x]
                    # Create a list to store the weights for the neighbors
                    weight_list = []
                    neighbors = []

                    # Iterate through all possible neighbors (6-connected neighbors)
                    for dz, dy, dx in [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)]:
                        nz, ny, nx = z + dz, y + dy, x + dx

                        # Skip if out of bounds
                        if not (0 <= nz < D and 0 <= ny < H and 0 <= nx < W):
                            continue

                        neighbor_T = temperature[nz, ny, nx]
                        neighbor_E = energy[nz, ny, nx]

                        # Compute the pointer (distance vector) between the current cell and the neighbor
                        pointer = torch.tensor([dx, dy, dz], dtype=torch.float32)  # Tensor for pointer
                        B_field_lines = torch.tensor([0, 1, 0], dtype=torch.float32)  # Tensor for B-field lines

                        # Compute the weight based on the distance and the B-field line component
                        if torch.norm(pointer) != 0:
                            # Compute weight based on B-field alignment (simplified)
                            lin_weight = (torch.norm(pointer @ B_field_lines) + 1) * 0.5
                            eps = torch.tensor(1e-2, device=device, dtype=torch.float32)  # Log transformation epsilon
                            log_weight = (torch.log(lin_weight + eps) - torch.log(eps)) / (torch.log(1 + eps) - torch.log(eps))

                            # Debug: Check for NaN in weight calculation
                            if torch.any(torch.isnan(log_weight)):
                                print(f"NaN detected in log_weight for cell ({z},{y},{x})")

                            # Calculate the thermal diffusion coefficient based on temperature
                            K = K0 * (cell_T / T0) ** (3 / 2) / 1e15
                            if K > 1e14:
                                print(K)
                                print("The fuck")
                                time.sleep(30)

                            # Calculate temperature gradient, ensure no division by zero
                            T_grad = (neighbor_T - cell_T) / (torch.norm(pointer) + 1e-5) / 1e15  # Add small value to prevent division by zero
                            if T_grad > 1e14:
                                print(T_grad)
                                print("The fuck")
                                time.sleep(30)

                            # Debug: Check if temperature gradient is too large or too small
                            if torch.any(torch.isnan(T_grad)):
                                print(f"NaN detected in temperature gradient at ({z},{y},{x})")
                            if torch.any(torch.isinf(T_grad)):
                                print(f"Inf detected in temperature gradient at ({z},{y},{x})")
                            if torch.norm(T_grad) > 1e6:
                                print(f"Large temperature gradient at ({z},{y},{x}): {T_grad}")

                            # Calculate the heat flux (diffused energy)
                            q = -K * log_weight * T_grad  # Heat flux equation
                            diffused_E = q * A * t_step
                            if diffused_E > 1e14:
                                print(diffused_E)
                                print("The fuck")
                                time.sleep(30)

                            # Debug: Check for NaNs in diffused energy
                            if torch.any(torch.isnan(diffused_E)):
                                print(f"NaN detected in diffused energy at ({z},{y},{x})")

                            # Apply the energy update
                            energy[z, y, x] += diffused_E
                            energy[nz, ny, nx] -= diffused_E

                            # Update the temperatures based on new energy
                            temperature[z, y, x] = ((2 * energy[z, y, x]) / (3 * kB)) / 1e15
                            temperature[nz, ny, nx] = ((2 * energy[nz, ny, nx]) / (3 * kB)) / 1e15
                            
                            #integrali, WEEEEEEEEEE
                            S_O = N_O /(kB * temperature[z, y, x])
                            G_part_O = quad(boltzmann, E_O_g, E_O_1, args=(S_O, temperature[z, y, x]))
                            L_part_O = quad(boltzmann, E_O_1, E_O_2, args=(S_O, temperature[z, y, x]))
                            H_part_O = quad(boltzmann, E_O_2, torch.inf, args=(S_O, temperature[z, y, x]))
                            S_N1 = N_N1 /(kB * temperature[z, y, x])
                            G_part_N1 = quad(boltzmann, E_N1_g, E_N1_1, args=(S_N1, temperature[z, y, x]))
                            L_part_N1 = quad(boltzmann, E_N1_1, E_N1_2, args=(S_N1, temperature[z, y, x]))
                            H_part_N1 = quad(boltzmann, E_N1_2, torch.inf, args=(S_N1, temperature[z, y, x]))
                            S_N2 = N_N2 /(kB * temperature[z, y, x])
                            G_part_N2 = quad(boltzmann, E_N2_g, E_N2_1, args=(S_N2, temperature[z, y, x]))
                            L_part_N2 = quad(boltzmann, E_N2_1, E_N2_2, args=(S_N2, temperature[z, y, x]))
                            H_part_N2 = quad(boltzmann, E_N2_2, torch.inf, args=(S_N2, temperature[z, y, x]))
                            O_g[z, y, x] = G_part_O
                            O_1[z, y, x] = L_part_O
                            O_2[z, y, x] = H_part_O
                            N1_g[z, y, x] = G_part_N1
                            N1_1[z, y, x] = L_part_N1
                            N1_2[z, y, x] = H_part_N1
                            N2_g[z, y, x] = G_part_N2
                            N2_1[z, y, x] = L_part_N2
                            N2_2[z, y, x] = H_part_N2
                            
                            S_O = N_O /(kB * temperature[nz, ny, nx])
                            G_part_O = quad(boltzmann, E_O_g, E_O_1, args=(S_O, temperature[nz, ny, nx]))
                            L_part_O = quad(boltzmann, E_O_1, E_O_2, args=(S_O, temperature[nz, ny, nx]))
                            H_part_O = quad(boltzmann, E_O_2, torch.inf, args=(S_O, temperature[nz, ny, nx]))
                            S_N1 = N_N1 /(kB * temperature[nz, ny, nx])
                            G_part_N1 = quad(boltzmann, E_N1_g, E_N1_1, args=(S_N1, temperature[nz, ny, nx]))
                            L_part_N1 = quad(boltzmann, E_N1_1, E_N1_2, args=(S_N1, temperature[nz, ny, nx]))
                            H_part_N1 = quad(boltzmann, E_N1_2, torch.inf, args=(S_N1, temperature[nz, ny, nx]))
                            S_N2 = N_N2 /(kB * temperature[nz, ny, nx])
                            G_part_N2 = quad(boltzmann, E_N2_g, E_N2_1, args=(S_N2, temperature[nz, ny, nx]))
                            L_part_N2 = quad(boltzmann, E_N2_1, E_N2_2, args=(S_N2, temperature[nz, ny, nx]))
                            H_part_N2 = quad(boltzmann, E_N2_2, torch.inf, args=(S_N2, temperature[nz, ny, nx]))
                            O_g[nz, ny, nx] = G_part_O
                            O_1[nz, ny, nx] = L_part_O
                            O_2[nz, ny, nx] = H_part_O
                            N1_g[nz, ny, nx] = G_part_N1
                            N1_1[nz, ny, nx] = L_part_N1
                            N1_2[nz, ny, nx] = H_part_N1
                            N2_g[nz, ny, nx] = G_part_N2
                            N2_1[nz, ny, nx] = L_part_N2
                            N2_2[nz, ny, nx] = H_part_N2

                        # Store the neighbor and its weight for particle movement
                        neighbors.append((nz, ny, nx))
                        weight_list.append(log_weight)
                    

                    # Move the particle to a new neighbor based on the weight distribution
                    if neighbors:  # Only proceed if there are neighbors to choose from
                        selected_neigh = random.choices(neighbors, weights=weight_list, k=1)[0]
                        new_z, new_y, new_x = selected_neigh

                        # Update particle position directly on the original has_particle tensor
                        if has_particle[z, y, x] > 0:
                            has_particle[new_z, new_y, new_x] = 1  # Move particle to the new neighbor
                            has_particle[z, y, x] = 0  # Clear the original position

    # Debugging print to check for NaNs in energy or temperature
    if torch.any(torch.isnan(energy)):
        print("Warning: NaN detected in energy after diffusion")
    if torch.any(torch.isnan(temperature)):
        print("Warning: NaN detected in temperature after diffusion")

import numpy as np
import time
import imageio
from vispy import scene

def generate_video_frames_with_cubes_vispy(energy, temperature, radiative_energy, threshold, video_file="simulation_with_cubes_vispy.mp4"):
    # Parameters
    N = energy.shape[0]  # Assuming cubic grid
    grid_size = [N, N, N]
    grid_center = np.array(grid_size) / 2

    # VisPy setup
    canvas = scene.SceneCanvas(keys='interactive', size=(1920, 1088), show=False)
    view = canvas.central_widget.add_view()
    view.camera = scene.cameras.TurntableCamera(
        fov=45, distance=np.max(grid_size) * 2, center=grid_center
    )

    # Add grid visualization (optional, similar to PyVista grid mesh)
    # grid_visual = scene.visuals.Box(width=grid_size[0], height=grid_size[1], depth=grid_size[2], edge_color='lightgray', parent=view.scene)

    # List to store frames for video creation
    frames = []

    # Iterate through simulation steps
    for step in range(30):
        print(f"Step {step + 1}: Starting calculations")
        excitation(energy, temperature, is_source, has_particle, O_g, O_1, O_2)
        print("Finished excitation")
        emission(energy, temperature, radiative_energy)
        print("Finished emission")
        diffusion(energy, temperature, has_particle, D, H, W)
        print("Calculations completed")

        # Find particle locations
        indices = (has_particle > 0).nonzero(as_tuple=True)
        x, y, z = [arr.cpu().numpy() for arr in indices]
        num_cubes = len(x)
        print(f"Step {step + 1}: max energy = {energy.max()}, max radiative energy = {radiative_energy.max()}, max temperature = {temperature.max()}")
        print(f"Now placing {num_cubes} cubes")

        # Remove all existing cubes (optional step)
        for obj in view.scene.children:
            if isinstance(obj, scene.visuals.Box): # and obj != grid_visual:
                obj.parent = None  # Detach the cube from the scene

        # Add cubes for the current frame
        if num_cubes > 0:
            for xi, yi, zi in zip(x, y, z):
                center = np.array([float(xi) + 0.5, float(yi) + 0.5, float(zi) + 0.5])
                cube = scene.visuals.Box(
                    width=0.5, height=0.5, depth=0.5,
                    color=(1, 0, 1, 0.3), edge_color='magenta', parent=view.scene,
                )
                cube.transform = scene.transforms.MatrixTransform()
                cube.transform.translate(center)

        # Render the current frame
        img = canvas.render()
        frames.append(img)
        print(f"Screenshot {step + 1} taken")

    # Create video
    with imageio.get_writer(video_file, fps=24) as writer:
        for frame in frames:
            writer.append_data(frame)

    print(f"Video saved to {video_file}")
    print(f"This video took {time.time() - start} seconds to render (send help)")

# Example usage
threshold = 4.02e12  # Define the radiative energy threshold
start = time.time()
generate_video_frames_with_cubes_vispy(energy, temperature, radiative_energy, threshold)