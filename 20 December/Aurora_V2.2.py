import torch
import numpy as np
import random
from vispy import scene
import time
import os
import cv2

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Constants
kB = 8.617 * 10**(-5)  # Boltzmann constant [eV/K]
t_step = 0.005
K = 1
N = 50
K0 = 2 * 1e-5   # Base heat diffusion coefficient
T0 = 300        # Reference temperature [K]
A = 1            # Cell's surface area [m^2]
D, H, W = N, N, N

exp_term = torch.exp(torch.tensor(-1 * t_step, device=device))  #tensor for the exp term of the radiative energy

B_field_lines = torch.tensor([0, 0, 1], device=device, dtype=torch.float32)  # Tensor for B-field lines
eps = torch.tensor(1e-2, device=device, dtype=torch.float32)  # Tensor for log transformation epsilon

neighbor_offsets = torch.tensor([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]], device=device)

# Initialize tensors
energy = torch.normal(mean=2e14, std=2e12, size=(D, H, W), device=device, dtype=torch.float64)
temperature = torch.normal(mean=1000,  std=20, size=(D, H, W), device=device, dtype=torch.float64)
radiative_energy = torch.zeros((D, H, W), device=device, dtype=torch.float64)
is_source = torch.zeros((D, H, W), device=device, dtype=torch.float64)
has_particle = torch.zeros((D, H, W), device=device, dtype=torch.float64)

# Set random source cells
for _ in range(N):
    is_source[_, N//2, N-1] = 1.0

# Vectorized excitation
def excitation(energy, temperature, is_source, has_particle, p):
    # Create a mask for cells where excitation occurs
    random_probs = torch.rand_like(is_source, device=device)
    mask = (is_source == 1.0) & (random_probs <= p)
    mask_1 = (has_particle == 1.0) & (random_probs <= p) & (is_source == 0)

    # Vectorized energy and temperature updates
    energy[mask] += 5e13
    has_particle[mask] = 1.0
    temperature[mask] = ((2 * energy[mask]) / (3 * kB)) / 1e15
    
    energy[mask_1] += 5e13
    temperature[mask_1] = ((2 * energy[mask_1]) / (3 * kB)) / 1e15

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

def diffusion(energy, temperature, has_particle, D, H, W, t_step, K0, T0, A, kB):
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
            pointer = torch.tensor([dx, dy, dz], dtype=torch.float32, device=device)  # Tensor for pointer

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
                T_grad = (neighbor_T - cell_T) / (torch.norm(pointer) + 1e-35) / 1e15  # Add small value to prevent division by zero

                # Calculate the heat flux (diffused energy)
                q = -K * log_weight * T_grad  # Heat flux equation
                diffused_E = q * A * t_step * 1e45
                
                # print(f"Diffused energy: {diffused_E}")

                # Apply the energy update
                energy[x, y, z] -= diffused_E
                energy[nx, ny, nz] += diffused_E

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
    if torch.any(torch.isnan(energy)):
        print("Warning: NaN detected in energy after diffusion")
        print(energy)
    if torch.any(torch.isnan(temperature)):
        print("Warning: NaN detected in temperature after diffusion")

color = (0.709588, 0.8916863, 0.02843, 0.3)

os.environ["VISPY_BACKEND"] = "glfw"

def generate_video_frames_with_cubes_vispy(energy, temperature, radiative_energy, output_folder="frames", video_file="Aurora_borealis.mp4"):
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)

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

    # Create an empty list to hold the cube visuals (initially empty)
    cube_visuals = []

    # Iterate through simulation steps
    for step in range(60):
        print(f"Step {step + 1}: Starting calculations")
        p = step * np.exp(-(step / 8)) * np.arctan(step)  # Arbitrary calculation for `p`
        if p <= 0.1:
            p = 0.1
        if p >= 0.7:
            p = 0.7

        # Apply the excitation, emission, and diffusion functions in batches
        excitation(energy, temperature, is_source, has_particle, p)
        emission(energy, temperature, radiative_energy)
        diffusion(energy, temperature, has_particle, D, H, W, t_step, K0, T0, A, kB)

        if step >= 1:
            threshold = torch.mean(radiative_energy) + (torch.mean(radiative_energy) / 10)
        else:
            threshold = 1e200

        # Capture the particle positions for the visualization
        indices = (has_particle > 0).nonzero(as_tuple=True)
        indices_1 = (radiative_energy > threshold).nonzero(as_tuple=True)
        i, j, k = [arr.cpu().numpy() for arr in indices_1]
        x, y, z = [arr.cpu().numpy() for arr in indices]
        num_cubes_1 = len(i)
        num_cubes = len(x)
        print(f"Now rendering {num_cubes} particles and {num_cubes_1} photon emissions")

        # Remove all existing cubes
        for obj in view.scene.children:
            if isinstance(obj, scene.visuals.Box):
                obj.parent = None
                markers.parent = None

        # Add cubes for the current frame
        if num_cubes > 0:
            markers = scene.visuals.Markers()
            marker_positions = np.array([[(xi + 0.5), (yi + 0.5), (zi + 0.5)] for xi, yi, zi in zip(x, y, z)])

            # Set data for the markers (points)
            markers.set_data(marker_positions, face_color=(0.709588, 0.8916863, 0.02843, 0.2), size=10, edge_color=(0.709588, 0.8916863, 0.02843, 0.2))

            # Add the markers to the view
            view.add(markers)

        if num_cubes_1 > 0:
            for ii, ji, ki in zip(i, j, k):
                center = np.array([float(ii) + 0.5, float(ji) + 0.5, float(ki) + 0.5])

                cube_1 = scene.visuals.Box(
                    width=0.5, height=0.5, depth=0.5,
                    color=color, edge_color=color, parent=view.scene,
                )
                cube_1.transform = scene.transforms.MatrixTransform()
                cube_1.transform.translate(center)
                cube_visuals.append(cube_1)

        # Render the current frame
        img = canvas.render(alpha=True)

        # Save the frame as a PNG file
        frame_path = os.path.join(output_folder, f"frame_{step:04d}.png")
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        cv2.imwrite(frame_path, img_bgr)

    # Create video using OpenCV
    frame_files = sorted([os.path.join(output_folder, f) for f in os.listdir(output_folder) if f.endswith('.png')])
    if not frame_files:
        raise FileNotFoundError("No frames were saved. Check if frames are being generated correctly.")
    frame = cv2.imread(frame_files[0])
    height, width, _ = frame.shape

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(video_file, fourcc, 10, (width, height))

    for frame_file in frame_files:
        frame = cv2.imread(frame_file)
        video_writer.write(frame)

    video_writer.release()
    print(f"Video saved to {video_file}")
    print(f"This video took {time.time() - start} seconds to render")

# Example usage
start = time.time()
generate_video_frames_with_cubes_vispy(energy, temperature, radiative_energy)
