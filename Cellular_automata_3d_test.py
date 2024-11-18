import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap
from scipy.special import expit

cmap = LinearSegmentedColormap.from_list("complex_gradient", ["#42db66", "#6696de", "#de669c"])
opacity_values = np.linspace(1, 256, num=256)

# Function to initialize the state with a random number of active cells based on a percentage of grid size
def initialize_random_state(grid_size, activation_percentage):
    # Calculate the total number of cells in the grid
    total_cells = np.prod(grid_size)
    
    # Calculate the number of active cells based on the desired activation percentage
    num_cells = int(total_cells * activation_percentage)
    
    # Initialize the grid with all cells as inactive (0)
    state = np.zeros(grid_size)
    
    # Randomly pick `num_cells` positions to set to 1
    active_cells = np.random.choice(np.prod(grid_size), num_cells, replace=False)
    np.unravel_index(active_cells, grid_size)
    state[np.unravel_index(active_cells, grid_size)] = 1
    
    return state

# Set grid size
grid_size = (10, 10, 10)

# Set the activation percentage
activation_percentage = 0.025  # 2.5% of the total grid size

# Initialize state with the adaptive number of random active cells
current_state = initialize_random_state(grid_size, activation_percentage)

# Define a custom 3D rule
def my_3d_rule(grid, neighbor_counts):
    activation_prob = 0.5  # Base probability of activation for explosion effect
    max_distance = np.linalg.norm(np.array(grid.shape))  # Maximum distance in the grid
    
    # Get the indices of currently active cells
    active_cells = np.argwhere(grid == 1)
    
    # If there are no active cells, return the current grid state
    if len(active_cells) == 0:
        return grid
    
    # Random directionality spread
    direction_choices = np.array([  # Possible directions of spread
        [1, 0, 0], [0, 1, 0], [0, 0, 1],  # Positive X, Y, Z
        [-1, 0, 0], [0, -1, 0], [0, 0, -1]  # Negative X, Y, Z
    ])
    
    # For each active cell, create "explosion lines" by activating cells in random directions
    decay_factor = np.zeros_like(grid, dtype=float)
    
    # Spread randomly in the X, Y, or Z directions for each active cell
    for cell in active_cells:
        for direction in direction_choices:
            # Randomly choose how far the line spreads in this direction
            spread_distance = np.random.randint(1, max_distance // 3)
            
            # Start at the active cell and move in the chosen direction
            for step in range(1, spread_distance):
                new_pos = cell + direction * step
                if np.all(new_pos >= 0) and np.all(new_pos < grid.shape):
                    decay_factor[tuple(new_pos)] += 1.0 / (step + 1)  # Decay as the wave moves outward
    
    # Normalize decay_factor to range [0, 1]
    decay_factor /= np.max(decay_factor)
    
    # Apply random flip with decay-based probability for activation
    random_flip = np.random.random(grid.shape) < (activation_prob * decay_factor)  # Apply direction-based activation
    
    # Dead cells activate probabilistically if they have 2+ neighbors and pass the random flip
    activation = (grid == 0) & (neighbor_counts >= 2) & random_flip
    
    # Live cells survive with 2 or 3 neighbors (classic survival rule)
    survival = (grid == 1) & ((neighbor_counts == 2) | (neighbor_counts == 3))
    
    # Death conditions:
    # 1. Death by isolation (fewer than 2 neighbors)
    death_isolation = (grid == 1) & (neighbor_counts < 2)
    
    # 2. Death by overpopulation (more than 3 neighbors)
    overpopulation = (grid == 1) & (neighbor_counts > 3)
    
    # Combine activation, survival, and both death conditions
    return activation | (survival & ~death_isolation & ~overpopulation)

# Calculate neighbors in 3D using convolution (this is more reliable)
def compute_neighbor_counts(grid):
    # Define the convolution kernel (a 3x3x3 cube, excluding the center)
    kernel = np.ones((3, 3, 3))
    kernel[1, 1, 1] = 0  # Center cell should not count itself
    
    # Perform the convolution (sum of neighbors)
    neighbor_count = np.zeros_like(grid, dtype=int)
    
    # Convolve with the kernel
    for x in range(1, grid.shape[0] - 1):
        for y in range(1, grid.shape[1] - 1):
            for z in range(1, grid.shape[2] - 1):
                # Get the 3x3x3 neighborhood around each cell
                neighborhood = grid[x-1:x+2, y-1:y+2, z-1:z+2]
                # Sum up the neighbors (excluding the center)
                neighbor_count[x, y, z] = np.sum(neighborhood * kernel)
    
    return neighbor_count

# Simulation loop
states = [current_state]  # Start with the current state initialized randomly

for _ in range(10):
    neighbor_counts = compute_neighbor_counts(current_state)
    current_state = my_3d_rule(current_state, neighbor_counts)
    states.append(current_state)

states = np.array(states)

# Final state for visualization
final_state = states[-1]

# Debug and normalize
print("Min value in final_state:", np.min(final_state))
print("Max value in final_state:", np.max(final_state))
print("Unique values in final_state:", np.unique(final_state))

if np.max(final_state) == np.min(final_state):
    print("Warning: Uniform state detected. Setting a default value for visualization.")
    final_state[0, 0, 0] = 1  # Add a single active cell to avoid rendering issues

# Normalize to 0-255 range
final_state = (final_state - np.min(final_state)) / (np.max(final_state) - np.min(final_state))
final_state = (final_state * 255).astype(np.uint8)

# Handle NaNs (if any)
final_state = np.nan_to_num(final_state, nan=0, posinf=255, neginf=0)

# Create a PyVista grid
grid = pv.ImageData()
grid.dimensions = np.array(final_state.shape) + 1
grid.cell_data["state"] = final_state.flatten()

# Plot the 3D automata with adjustments
plotter = pv.Plotter(image_scale=2, off_screen=True, window_size=(1920, 1080))  # Increase window size

# Add the volume data (this represents the automata state)
# Disable the automatic color bar using show_scalar_bar=False
plotter.add_volume(grid, scalars="state", opacity=opacity_values, cmap=cmap, show_scalar_bar=False)

# Now manually add the color bar with the desired properties
plotter.add_scalar_bar(title="State Value", vertical=True, width=0.02, position_x=0.85)

# Add grid lines and axes for better readability
plotter.add_axes()  # Add axes for orientation
plotter.show_grid()  # Add grid lines to the plot

# Show the plot
plotter.show()

# Save a screenshot
plotter.screenshot("Screenshot_1.png")
