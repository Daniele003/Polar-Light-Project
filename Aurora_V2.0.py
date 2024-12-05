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
N = 30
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
for _ in range(30):
    #x, y = random.randint(0, N-1), random.randint(N//2 - 3, N//2 + 3)
    is_source[_, N//2, N-1] = 1.0

# Vectorized excitation
def excitation(energy, temperature, is_source, has_particle, p):
    # Create a mask for cells where excitation occurs
    random_probs = torch.rand_like(is_source, device=device)
    mask = (is_source == 1.0) & (random_probs <= p)

    # Vectorized energy and temperature updates
    energy[mask] += 2e12
    has_particle[mask] = 1.0
    temperature[mask] = ((2 * energy[mask]) / (3 * kB)) / 1e15

exp_term = torch.exp(torch.tensor(-1 * t_step, device=energy.device))

# Vectorized emission
def emission(energy, temperature, radiative_energy):
    mask = energy > 1e14

    # Vectorized computation of radiative energy
    radiative_energy[mask] = energy[mask] * (1 - exp_term)
    
    # Ensure no overflow
    radiative_energy[mask] = torch.minimum(radiative_energy[mask], energy[mask])
    
    # Update energy and temperature based on radiative energy
    energy[mask] -= radiative_energy[mask]
    temperature[mask] = ((2 * energy[mask]) / (3 * kB)) / 1e15

neighbor_offsets = torch.tensor([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]])

# Function to get neighbors in a batch operation (all particles at once)
def get_neighbors(z, y, x, grid_size):
    # Apply neighbor offsets to each particle position (using modular arithmetic for periodic boundaries)
    neighbors = []
    for dz, dy, dx in neighbor_offsets:
        nz = (z + dz) % grid_size[0]
        ny = (y + dy) % grid_size[1]
        nx = (x + dx) % grid_size[2]
        neighbors.append((nz, ny, nx))
    return neighbors

B_field_lines = torch.tensor([0, 0, 1], dtype=torch.float32)  # Tensor for B-field lines
eps = torch.tensor(1e-2, device=device, dtype=torch.float32)  # Log transformation epsilon

def diffusion(energy, temperature, has_particle, D, H, W, t_step=0.005, K0=2e-5, T0=300, A=1, kB=8.617e-5):
    # Create a mask to identify all particles in the grid
    particle_mask = has_particle == 1

    # Get the indices where particles are located (non-zero entries)
    indices = torch.nonzero(particle_mask, as_tuple=False)

    for x, y, z in indices:
        # The current cell's temperature and energy
        cell_T = temperature[x, y, z]
        cell_E = energy[x, y, z]
        # Create a list to store the weights for the neighbors
        weight_list = []
        neighbors = []

        # Iterate through all possible neighbors (6-connected neighbors)
        for dx, dy, dz in [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)]:
            nx, ny, nz = x + dx, y + dy, z + dz

            # Skip if out of bounds
            if not (0 <= nx < D and 0 <= ny < H and 0 <= nz < W):
                continue

            neighbor_T = temperature[nx, ny, nz]
            neighbor_E = energy[nx, ny, nz]

            # Compute the pointer (distance vector) between the current cell and the neighbor
            pointer = torch.tensor([dx, dy, dz], dtype=torch.float32)  # Tensor for pointer

            # Compute the weight based on the distance and the B-field line component
            if torch.norm(pointer) != 0:
                # Compute weight based on B-field alignment (simplified)
                lin_weight = (torch.norm(pointer @ B_field_lines) + 1) * 0.5
                if lin_weight == 0.5:
                    lin_weight = 0.007
                log_weight = ((torch.log(lin_weight + eps) - torch.log(eps)) / (torch.log(1 + eps) - torch.log(eps)))

                # Calculate the thermal diffusion coefficient based on temperature
                K = K0 * (cell_T / T0) ** (3 / 2) / 1e15

                # Calculate temperature gradient, ensure no division by zero
                T_grad = (neighbor_T - cell_T) / (torch.norm(pointer) + 1e-5) / 1e15  # Add small value to prevent division by zero

                # Calculate the heat flux (diffused energy)
                q = -K * log_weight * T_grad  # Heat flux equation
                diffused_E = q * A * t_step

                # Apply the energy update
                energy[x, y, z] += diffused_E
                energy[nx, ny, nz] -= diffused_E

                # Update the temperatures based on new energy
                temperature[x, y, z] = ((2 * energy[x, y, z]) / (3 * kB)) / 1e15
                temperature[nx, ny, nz] = ((2 * energy[nx, ny, nz]) / (3 * kB)) / 1e15

            # Store the neighbor and its weight for particle movement
            neighbors.append((nx, ny, nz))
            weight_list.append(log_weight)

        # Move the particle to a new neighbor based on the weight distribution
        if neighbors:  # Only proceed if there are neighbors to choose from
            selected_neigh = random.choices(neighbors, weights=weight_list, k=1)[0]
            new_x, new_y, new_z = selected_neigh

            # Now, use a mask to move the particle:
            # Set the new position in `has_particle` to 1 (indicating particle is now there)
            has_particle[new_x, new_y, new_z] = 1
            # Set the old position to 0 (clear the original position)
            has_particle[x, y, z] = 0

    # Ensure that any NaNs are handled
    """if torch.any(torch.isnan(energy)):
        print("Warning: NaN detected in energy after diffusion")
    if torch.any(torch.isnan(temperature)):
        print("Warning: NaN detected in temperature after diffusion")"""

import numpy as np
import time
import imageio
from vispy import scene
from vispy.scene import visuals
import os

os.environ["VISPY_BACKEND"] = "glfw"

def generate_video_frames_with_cubes_vispy(energy, temperature, radiative_energy, video_file="simulation_with_cubes_vispy.mp4"):
    # Parameters
    N = energy.shape[0]  # Assuming cubic grid
    grid_size = [N, N, N]
    grid_center = np.array(grid_size) / 2

    # VisPy setup
    canvas = scene.SceneCanvas(keys='interactive', size=(1920, 1088), show=False, bgcolor=(0.145098, 0.156863, 0.313725))
    view = canvas.central_widget.add_view()
    view.camera = scene.cameras.TurntableCamera(
        fov=45, distance=np.max(grid_size) * 2, center=grid_center
    )

    # List to store frame data
    frames = []

    # Create an empty list to hold the cube visuals (initially empty)
    cube_visuals = []

    # Iterate through simulation steps
    for step in range(60):
        print(f"Step {step + 1}: Starting calculations")
        p = step * np.exp(-(step / 8)) * np.arctan(step)    # The 8 works only for 60 steps, if you have more steps you need to change it
        # Apply the excitation, emission, and diffusion functions in batches
        excitation(energy, temperature, is_source, has_particle, p)
        emission(energy, temperature, radiative_energy)
        diffusion(energy, temperature, has_particle, D, H, W)

        # Capture the particle positions for the visualization
        indices = (has_particle > 0).nonzero(as_tuple=True)
        x, y, z = [arr.cpu().numpy() for arr in indices]
        num_cubes = len(x)
        print(f"Placing {num_cubes} cubes")

        # Remove all existing cubes (optional step, only if needed)
        for obj in view.scene.children:
            if isinstance(obj, visuals.Box): 
                obj.parent = None

        # Add cubes for the current frame
        if num_cubes > 0:
            for xi, yi, zi in zip(x, y, z):
                center = np.array([float(xi) + 0.5, float(yi) + 0.5, float(zi) + 0.5])

                color = (0.709588, 0.8916863, 0.02843)
                
                # Create and add the cube to the scene
                cube = visuals.Box(
                    width=0.5, height=0.5, depth=0.5,
                    color=(0.709588, 0.8916863, 0.02843, 0.3), edge_color = color, parent=view.scene,
                )
                cube.transform = scene.transforms.MatrixTransform()
                cube.transform.translate(center)
                cube_visuals.append(cube)

        # Render the current frame
        img = canvas.render()
        frames.append(img)

    # Create video
    with imageio.get_writer(video_file, fps=24) as writer:
        for frame in frames:
            writer.append_data(frame)

    print(f"Video saved to {video_file}")
    print(f"This video took {time.time() - start} seconds to render (send help)")

# Example usage
start = time.time()
generate_video_frames_with_cubes_vispy(energy, temperature, radiative_energy)