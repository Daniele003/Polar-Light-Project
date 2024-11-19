import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap
import time
import imageio

# Timer
start = time.time()

# Custom colormap for visualization
cmap = LinearSegmentedColormap.from_list("complex_gradient", ["#42db66", "#6696de", "#de669c"])
opacity_values = np.linspace(1, 256, num=256)

# Function to initialize the state with a random number of active cells
def initialize_random_state(grid_size, activation_percentage):
    total_cells = np.prod(grid_size)
    num_cells = int(total_cells * activation_percentage)
    state = np.zeros(grid_size)
    active_cells = np.random.choice(np.prod(grid_size), num_cells, replace=False)
    np.unravel_index(active_cells, grid_size)
    state[np.unravel_index(active_cells, grid_size)] = 1
    return state

# Set grid size and activation percentage
N = 10
grid_size = (N, N, N)  # Fixed grid size
center_of_grid = np.array(grid_size) / 2  # (5, 5, 5) for a 10x10x10 grid
activation_percentage = 0.1
current_state = initialize_random_state(grid_size, activation_percentage)

# Function defining the rule for state update
def my_3d_rule(grid, neighbor_counts):
    activation_prob = 0.5
    max_distance = np.linalg.norm(np.array(grid.shape))
    active_cells = np.argwhere(grid == 1)
    if len(active_cells) == 0:
        return grid
    direction_choices = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]])
    decay_factor = np.zeros_like(grid, dtype=float)
    for cell in active_cells:
        for direction in direction_choices:
            spread_distance = np.random.randint(1, max_distance // 3)
            for step in range(1, spread_distance):
                new_pos = cell + direction * step
                if np.all(new_pos >= 0) and np.all(new_pos < grid.shape):
                    decay_factor[tuple(new_pos)] += 1.0 / (step + 1)
    decay_factor /= np.max(decay_factor)
    random_flip = np.random.random(grid.shape) < (activation_prob * decay_factor)
    activation = (grid == 0) & (neighbor_counts >= 2) & random_flip
    survival = (grid == 1) & ((neighbor_counts == 2) | (neighbor_counts == 3))
    death_isolation = (grid == 1) & (neighbor_counts < 2)
    overpopulation = (grid == 1) & (neighbor_counts > 3)
    return activation | (survival & ~death_isolation & ~overpopulation)

# Function to compute neighbor counts using convolution
def compute_neighbor_counts(grid):
    kernel = np.ones((3, 3, 3))
    kernel[1, 1, 1] = 0
    neighbor_count = np.zeros_like(grid, dtype=int)
    for x in range(1, grid.shape[0] - 1):
        for y in range(1, grid.shape[1] - 1):
            for z in range(1, grid.shape[2] - 1):
                neighborhood = grid[x-1:x+2, y-1:y+2, z-1:z+2]
                neighbor_count[x, y, z] = np.sum(neighborhood * kernel)
    return neighbor_count

# Create the plotter
plotter = pv.Plotter(off_screen=True, window_size=(1920, 1080))

# Let's add a larger bounding box to show the whole grid
grid_bounds = np.array(grid_size) * 0.5  # Make grid bounds visible in the camera's view
grid_mesh = pv.Cube(center=(5, 5, 5), x_length=grid_bounds[0], y_length=grid_bounds[1], z_length=grid_bounds[2])

# Set the camera position based on the grid size
grid_center = np.array(grid_size) / 2  # Center of the grid
camera_distance = np.max(grid_size) * 2  # Distance away from the grid for a good view
camera_position = grid_center + np.array([camera_distance, camera_distance, camera_distance])

# Define the camera position and FOV
cpos = [
    tuple(camera_position),  # Camera position
    tuple(grid_center),      # Focal point (center of the grid)
    (0, 0, 1)                # Camera view-up vector (upright)
]

# Set up the plotter and add static elements
# plotter = pv.Plotter(off_screen=True, window_size=(1920, 1080))
plotter.add_axes()
plotter.show_grid()

# Add the grid mesh
grid_mesh = pv.Cube(center=grid_center, x_length=grid_size[0], y_length=grid_size[1], z_length=grid_size[2])
plotter.add_mesh(grid_mesh, color="lightgray", show_edges=True, opacity=0)

# Apply the camera position explicitly
plotter.camera_position = cpos
plotter.camera.clipping_range = (1.0, 50.0)  # Optional: Adjust clipping range for better depth
plotter.camera.fov = 45  # Optional: Adjust the field of view

# Render once to ensure the camera settings are applied before the loop
plotter.show(auto_close=False, interactive_update=True, full_screen=True)

# Initialize the active cells
active_cells = np.argwhere(current_state == 1)

grid_mesh = pv.Cube(
    center=(grid_size[0] / 2, grid_size[1] / 2, grid_size[2] / 2),  # Center based on grid size
    x_length=grid_size[0],  # Adaptive length
    y_length=grid_size[1],  # Adaptive width
    z_length=grid_size[2]   # Adaptive height
)

# Add the grid mesh to the plotter
plotter.add_mesh(grid_mesh, color="lightgray", show_edges=True, opacity=0)

# List to store references to the active cell meshes
active_cell_meshes = []

# List to save all frames
frames = []

# Loop through the steps to animate all steps
for step in range(60):  # Number of steps in the animation
    
    # Debug line
    print(f"Still alive at step number {step}")
    
    # Compute the next state using the rule
    
    neighbor_counts = compute_neighbor_counts(current_state)
    current_state = my_3d_rule(current_state, neighbor_counts)

    # Find the active cells (cells with value 1)
    active_cells = np.argwhere(current_state == 1)

    # Create meshes for the active cells
    meshes = []
    for index in active_cells:
        center = np.array(index, dtype=float)
        cube = pv.Cube(center=center, x_length=0.5, y_length=0.5, z_length=0.5)
        #cube = pv.Sphere(center=center, radius=0.25)
        meshes.append(cube)

    # Combine the meshes into a single mesh object
    if meshes:
        combined_mesh = meshes[0]
        for mesh in meshes[1:]:
            combined_mesh = combined_mesh.merge(mesh)

        # Remove previous active cell meshes (without affecting the grid or axes)
        for mesh_actor in active_cell_meshes:
            plotter.remove_actor(mesh_actor)

        # Add the new combined mesh to the plotter
        active_cell_meshes = [plotter.add_mesh(combined_mesh, color="magenta", show_edges=True, opacity=0.3)]

        # Update the plot for the current state
        plotter.render()

        # Capture the current frame for video output
        img = plotter.screenshot()
        frames.append(img)

    # Process events to allow window updates
    plotter.iren.process_events()

    # Pause to create the animation effect
    time.sleep(0.1)  # Adjust the speed of the animation by modifying the sleep time

# Saving the frames as a video
imageio.mimsave(f'aurora_boreale_{N}.mp4', frames, fps=24)

# End timer
print(f"The simulation for N = {N} took {time.time() - start:.5f} seconds to complete")

# Finally, display the window to keep it open after the animation completes
plotter.show(auto_close=False)