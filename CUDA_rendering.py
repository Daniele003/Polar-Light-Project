import torch
import time
import pyvista as pv
import numpy as np
import imageio
from torch.cuda.amp import autocast

# Set device for CUDA (GPU) or CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Function to initialize the state with a random number of active cells
def initialize_random_state(grid_size, activation_percentage):
    total_cells = np.prod(grid_size)
    num_cells = int(total_cells * activation_percentage)
    state = np.zeros(grid_size, dtype=np.float32)
    active_cells = np.random.choice(np.prod(grid_size), num_cells, replace=False)
    np.unravel_index(active_cells, grid_size)
    state[np.unravel_index(active_cells, grid_size)] = 1
    return state

# Optimized compute_neighbor_counts using GPU
def compute_neighbor_counts_v6(grid):
    directions = torch.tensor(
        [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1],
         [-1, -1, 0], [-1, 1, 0], [1, -1, 0], [1, 1, 0], [-1, 0, -1], [-1, 0, 1],
         [1, 0, -1], [1, 0, 1], [0, -1, -1], [0, -1, 1], [0, 1, -1], [0, 1, 1],
         [-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1], [1, -1, -1], [1, -1, 1],
         [1, 1, -1], [1, 1, 1]], dtype=torch.int32, device=grid.device)

    # Efficiently compute neighbor counts using tensor operations
    neighbor_count = torch.zeros_like(grid, dtype=torch.float32, device=grid.device)

    for direction in directions:
        shifted_grid = torch.roll(grid, shifts=direction.tolist(), dims=(0, 1, 2))
        neighbor_count += shifted_grid.float()

    return neighbor_count

import torch
import torch.nn.functional as F

def my_3d_rule_v9(grid, neighbor_counts, max_distance):
    activation_prob = 0.5
    device = grid.device  # Ensure device consistency

    # Convert grid to float if it's not already (for floating-point operations)
    grid = grid.to(torch.float32)

    # Directions for neighbor shifts (6 neighbor directions)
    direction_choices = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=torch.int32, device=device)

    # Precompute decay factor tensor (this will be used for spread)
    decay_factor = torch.zeros_like(grid, dtype=torch.float32, device=device)

    # Efficiently calculate the decay factor for all directions using convolution
    # Create a kernel for 3x3x3 convolution (sum of neighbors)
    kernel = torch.tensor([[[0, 1, 0], [1, 1, 1], [0, 1, 0]],
                           [[0, 1, 0], [1, 1, 1], [0, 1, 0]],
                           [[0, 1, 0], [1, 1, 1], [0, 1, 0]]], dtype=torch.float32, device=device)
    kernel = kernel.unsqueeze(0).unsqueeze(0)  # Shape: (1, 1, 3, 3, 3)
    
    # Apply convolution to get the neighbor counts
    neighbor_counts = F.conv3d(grid.unsqueeze(0).unsqueeze(0), kernel, padding=1).squeeze()

    # Active cells are the ones that are alive (grid == 1)
    active_cells = torch.nonzero(grid == 1, as_tuple=False)

    # Randomly generate spread distances (avoid looping over cells one by one)
    spread_distance = torch.randint(1, int(max_distance // 3), (active_cells.size(0),), device=device)

    # Instead of looping, vectorize the spreading operation
    for direction in direction_choices:
        # Apply spread for all active cells in parallel
        direction = direction.to(device).float()
        offsets = active_cells.float() + direction * spread_distance.unsqueeze(1)

        # Ensure positions are within the grid bounds (convert offsets to integers for bitwise operations)
        offsets = offsets.long()  # Convert offsets to integers for comparison

        # Compare with grid size using integers (convert grid.shape to long tensor)
        valid_mask = (offsets >= 0) & (offsets < torch.tensor(grid.shape, dtype=torch.int64, device=device))

        # Ensure that only valid offsets are used
        valid_mask = valid_mask.all(dim=1)  # Check if all directions are valid
        
        # Update decay factor for valid positions
        decay_factor[tuple(offsets[valid_mask].T)] += 1.0 / (spread_distance[valid_mask] + 1)

    # Normalize decay factor
    decay_factor /= torch.max(decay_factor)

    # Clamping the decay factor for better behavior
    decay_factor = torch.clamp(decay_factor, min=0.2, max=1.0)

    # Generate a random tensor for flip decision (pre-allocated and reused)
    rand_tensor = torch.rand_like(grid.float(), device=device)

    # Compute activation condition for the entire grid using vectorization
    activation_condition = (grid == 0) & (neighbor_counts >= 2) & (rand_tensor < (activation_prob * decay_factor))

    # Compute survival condition (still alive based on neighbor counts)
    survival_condition = (grid == 1) & ((neighbor_counts == 2) | (neighbor_counts == 3))

    # Death conditions due to isolation or overpopulation
    death_isolation = (grid == 1) & (neighbor_counts < 2)
    overpopulation = (grid == 1) & (neighbor_counts > 3)

    # Combine conditions: new activation, survival, and death conditions
    new_grid = activation_condition | (survival_condition & ~death_isolation & ~overpopulation)

    return new_grid

# Function to run the simulation
def run_simulation_v3():
    N = 40  # Grid size (can be adjusted)
    grid_size = (N, N, N)
    activation_percentage = 0.1
    current_state = initialize_random_state(grid_size, activation_percentage)
    current_state_tensor = torch.tensor(current_state, dtype=torch.float32, device=device)

    # Create the plotter
    plotter = pv.Plotter(off_screen=True, window_size=(1920, 1080))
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

    # Initialize active cell meshes list
    active_cell_meshes = []
    frames = []

    # Function to update active cell meshes
    def update_active_cells_mesh(plotter, meshes, active_cell_meshes):
        for mesh_actor in active_cell_meshes:
            plotter.remove_actor(mesh_actor)

        if meshes:
            combined_mesh = meshes[0]
            for mesh in meshes[1:]:
                combined_mesh = combined_mesh.merge(mesh)

            active_cell_meshes = [plotter.add_mesh(combined_mesh, color="magenta", show_edges=True, opacity=0.3)]
        else:
            active_cell_meshes = []

        return active_cell_meshes

    # Main simulation loop
    for step in range(240):  # Number of steps in the animation
        print(f"Running step {step}")
        
        print(f"Memory allocated: {torch.cuda.memory_allocated() / 1e9} GB")
        print(f"Memory cached: {torch.cuda.memory_reserved() / 1e9} GB")

        # Track the maximum memory used by the GPU during the operation
        print(f"Max memory allocated: {torch.cuda.max_memory_allocated() / 1e9} GB")

        # Compute neighbor counts and apply the rule efficiently on the GPU
        neighbor_counts = compute_neighbor_counts_v6(current_state_tensor)
        with torch.autocast(device_type='cuda', dtype=torch.float16):  # Change the dtype as needed
            neighbor_counts = compute_neighbor_counts_v6(current_state_tensor)
            current_state_tensor = my_3d_rule_v9(current_state_tensor, neighbor_counts, np.linalg.norm(current_state_tensor.shape))

        # Convert tensor to a mesh for active cells
        active_cells = torch.nonzero(current_state_tensor == 1)
        meshes = []
        for index in active_cells:
            center = index.cpu().numpy().astype(float)
            cube = pv.Cube(center=center, x_length=0.5, y_length=0.5, z_length=0.5)
            meshes.append(cube)

        active_cell_meshes = update_active_cells_mesh(plotter, meshes, active_cell_meshes)

        # Capture the current frame for video output
        img = plotter.screenshot()
        frames.append(img)

        # Process events to allow window updates
        plotter.iren.process_events()

    # Save the frames as a video
    imageio.mimsave(f'aurora_boreale_{N}_GPU_test.mp4', frames, fps=24)
    print(f"The simulation for N = {N} took {time.time() - start:.5f} seconds to complete")

# Start the simulation
start = time.time()
run_simulation_v3()