import torch
import random
import pandas as pd
import pyvista as pv
import imageio
import numpy as np
import time

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Constants
kB = 8.617 * 10**(-5)  # Boltzmann constant [eV/K]
t_step = 0.005
K = 1
N = 60
K0 = 2 * 1e-5   # Base heat diffusion coefficient
T0 = 300        # Reference temperature [K]
A = 1            # Cell's surface area [m^2]
D, H, W = N, N, N

# Initialize tensors
energy = torch.normal(mean=2e14, std=2e12, size=(D, H, W), device=device, dtype=torch.float64)
temperature = torch.normal(mean=1000,  std=20, size=(D, H, W), device=device, dtype=torch.float64)
numerosity = torch.ones((D, H, W), device=device, dtype=torch.float64) * 5e15
radiative_energy = torch.zeros((D, H, W), device=device, dtype=torch.float64)
is_source = torch.zeros((D, H, W), device=device, dtype=torch.float64)
has_particle = torch.zeros((D, H, W), device=device, dtype=torch.float64)

# Set random source cells
for _ in range(N//2):
    x, y = random.randint(0, N-1), random.randint(0, N-1)
    is_source[x, y, N-1] = 1.0

# Vectorized excitation
def excitation(energy, temperature, is_source, has_particle):
    p = 0.7
    random_probs = torch.rand_like(is_source, device=device)
    mask = (is_source == 1.0) & (random_probs <= p)
    energy[mask] += 2e12
    has_particle[mask] = 1.0
    temperature[mask] = ((2 * energy[mask]) / (3 * kB)) / 1e15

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
    for z in range(0, D):  # Depth (Z) direction
        for y in range(0, H):  # Height (Y) direction
            for x in range(0, W):  # Width (X) direction
                if has_particle[z, y, x] > 0:  # If a particle exists at this position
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

def generate_video_frames_with_cubes(energy, temperature, radiative_energy, threshold, video_file="simulation_with_cubes.mp4"):
    # Create the plotter and set up the camera
    plotter = pv.Plotter(off_screen=True, window_size=(1920, 1080))

    # Grid size and camera setup
    grid_size = [N, N, N]
    grid_center = np.array(grid_size) / 2  # Center of the grid
    camera_distance = np.max(grid_size) * 2  # Distance away from the grid for a good view
    camera_position = grid_center + np.array([camera_distance, camera_distance, camera_distance])

    # Define the camera position and FOV
    cpos = [
        tuple(camera_position),  # Camera position
        tuple(grid_center),      # Focal point (center of the grid)
        (0, 0, 1)                # Camera view-up vector (upright)
    ]

    plotter.add_axes()
    plotter.show_grid()

    # Create the grid mesh
    grid_mesh = pv.Cube(center=grid_center, x_length=grid_size[0], y_length=grid_size[1], z_length=grid_size[2])
    plotter.add_mesh(grid_mesh, color="lightgray", show_edges=True, opacity=0)

    # Apply the camera settings
    plotter.camera_position = cpos
    plotter.camera.clipping_range = (1.0, 50.0)
    plotter.camera.fov = 45

    # Render once to ensure the camera settings are applied before the loop
    plotter.show(auto_close=False, interactive_update=True, full_screen=True)

    # List to store frames for video creation
    frames = []

    # Iterate through simulation steps
    for step in range(480):     # WARNING, this should take approximately 10 hours
        print(f"Step {step + 1}: Starting calculations")
        excitation(energy, temperature, is_source, has_particle)
        print("Finished excitation")
        emission(energy, temperature, radiative_energy)
        print("Finished emission")
        diffusion(energy, temperature, has_particle, D, H, W)
        print("Calculations completed")

        # Filter regions where radiative_energy > threshold
        indices = (has_particle > 0).nonzero(as_tuple=True)
        x, y, z = [arr.cpu().numpy() for arr in indices]
        num_cubes = len(x)
        print(f"Step {step + 1}: max energy = {energy.max()}, max radiative energy = {radiative_energy.max()}, max temperature = {temperature.max()}")

        # Remove old meshes (reset the plotter mesh for each frame)
        plotter.clear()

        # If cubes need to be added, create them and add to plotter
        if num_cubes > 0:
            for xi, yi, zi in zip(x, y, z):
                # Convert indices to float and center the cube
                center = (float(xi) + 0.5, float(yi) + 0.5, float(zi) + 0.5)
                cube = pv.Cube(center=center, x_length=0.5, y_length=0.5, z_length=0.5)
                plotter.add_mesh(cube, color="magenta", show_edges=True, opacity=0.3)

        # Capture the current frame for video output
        img = plotter.screenshot()
        if img is None:
            print("Screenshot capture failed!")
        else:
            frames.append(img)

        # Process events to allow window updates
        plotter.iren.process_events()

    # Create video
    with imageio.get_writer(video_file, fps=24) as writer:
        for frame in frames:
            writer.append_data(frame)

    print(f"Video saved to {video_file}")
    print(f"This video took {time.time() - start} to render (send help)")

# Generate video with cubes
threshold = 4.02e12  # Define the radiative energy threshold
start = time.time()
generate_video_frames_with_cubes(energy, temperature, radiative_energy, threshold)