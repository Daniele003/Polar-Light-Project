import numpy as np
from scipy.integrate import quad
import random
import pyvista as pv
import imageio
import torch
from torch.cuda.amp import autocast
import time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cpu":
    print("Running on CPU")
else:
    print("CUDA is available!")

class Cell:
    kB = 8.617 * 10**(-5)  # Boltzmann constant [eV/K]
    boltzmann = lambda E, A, T: A * torch.exp(-torch.tensor(E, dtype=torch.float32) / (Cell.kB * T))

    species = {
        "O": 1e11,   # particles/m^3
        "N": 1e11,   # "           "
        "N2": 5e15   # "           "
    }
    
    species_energies = {
        "O": [0, 1.97, 2.22],    # energies [eV]
        "N": [0, 1.89, 2.38],    # "           "
        "N2": [0, 1.63, 3.17]    # "           "
    }
    
    species_rgb_spectrum = {
        "O": [0, (255,79,0), (189,255,0)],
        "N": [0, (245,0,0), (54,255,0)],
        "N2": [0, (148,0,0), (123,0,145)]
    }

    def __init__(self, energy, position, species=species):
        self.energy = energy
        self.position = position
        self.species = species
        self.spectrum = {}  # {O: {1.97}}

        self.T = (2 * self.energy) / (3 * self.kB) / 1e15
        self.species_energy_states = self._calculate_species_energy_states()
        self.radiative_energy = 0 # this gets updated by the rules

        self.is_source = False
        self.has_particle = False
        self.neighbors = []

    def _temperature_update(self, energy):
        self.T = (2 * energy) / (3 * Cell.kB) / 1e15
    
    def _calculate_species_energy_states(self):
        species_energy_states = {}

        for species, N in self.species.items():

            A = N / (Cell.kB * self.T)
            energies = np.array(self.species_energies.get(species))
            
            G_part, _ = quad(Cell.boltzmann, energies[0], energies[1], args = (A, self.T))
            H_part, _ = quad(Cell.boltzmann, energies[2], np.inf, args=(A, self.T), epsrel=1e-1)
            L_part, _ = quad(Cell.boltzmann, energies[1], energies[2], args=(A, self.T), epsrel=1e-1)
            
            species_energy_states[species] = {0: G_part, 1: L_part, 2: H_part}
        
        return species_energy_states
    
    def show(self):
        print(f"""
        Energy          : {self.energy} eV
        Temperature     : {self.T} K
        Position        : {self.position}
        Species         : {self.species}
        Species Energies: {self.species_energies}
        Energy States   : {self.species_energy_states}
        Is Source       : {self.is_source}
        Has Particle    : {self.has_particle}
        N° neigh's      : {len(self.neighbors)}
        spectrum        : {self.spectrum}
        """)



class CellularAutomata:

    parallelepiped = lambda x, y, z, a, b, c: x <= a and y <= b and z <= c
    cube = lambda x, y, z, l: x <= l and y <= l and z <= l
    sphere = lambda x, y, z, r: x**2 + y**2 + z**2 <= r**2
    elissoid = lambda x, y, z, a, b, c: (x**2 / a**2) +(y**2 / b**2) + (z**2 / c**2) <= 1
    
    @staticmethod
    def excitation(cell):
        k = .7     # prob excitation
        if cell.is_source and random.random() <= k:
            cell.energy += 5 * 1e13     # for now static
            cell._temperature_update(cell.energy)
            cell.species_energy_states = cell._calculate_species_energy_states()
            cell.has_particle = True
        else:
            # radiation wasn't received so
            cell.has_particle = False # NEW

    @staticmethod
    def emission(cell):
        t_step = .02
        K = 1
        # maybe too high a value...
        # consider using a threshold instead
        if cell.energy > 1e13:
            cell.radiative_energy = cell.energy * (1 - np.exp(-K * t_step)) / 1e3
            cell.energy -= cell.radiative_energy
            cell._temperature_update(cell.energy)

            old_states = cell.species_energy_states   # needed in spectrum
            cell.species_energy_states = cell._calculate_species_energy_states()
            new_states = cell.species_energy_states   # needed in spectrum

            cell.spectrum = {
                key: {
                    rgb: 0 if (new_states[key][i] - old_states[key][i]) > 0 else abs(new_states[key][i] - old_states[key][i])
                    for i, rgb in enumerate(Cell.species_rgb_spectrum[key]) if rgb != 0
                }
                for key in old_states
            }

    @staticmethod
    def diffusion(cell):
        t_step = 0.02   # <-- reduce this to ～1/2000
        K = 1   # heat diffusion coeff.
        A = 1   # cell's surface [m^2]
        weight_list = []
        for neigh in cell.neighbors:

            # consider moltiplying pointer by cell's lenght (～1e3)
            pointer = np.array(neigh.position) - np.array(cell.position)
            B_field_lines = np.array([0,1,0])

            if np.linalg.norm(pointer) != 0:    # avoids ZeroDivisionError

                # computes a weight based on B field lines
                # the weight has to be converted into logarithmic scale space
                # to better distribute diffusion to the neigh's
                # (instead of current linear scale space)
                lin_weight = (np.linalg.norm(pointer @ B_field_lines) + 1) * .5
                eps = 1e-2  # the smaller epsilon the harsher the log transformation (eps>0 !)
                log_weight = (np.log(lin_weight + eps) - np.log(eps)) / (np.log(1 + eps) - np.log(eps))

                # temperature dependence of K = K(T)...
                K0 = 2 * 1e-5
                T0 = 300
                K = K0 * (cell.T / T0)**(3/2)

                T_grad = (neigh.T - cell.T) / np.linalg.norm(pointer) 
                q = -K * log_weight * T_grad     # NEW
                diffused_E = q * A * t_step

                # updates energies
                cell.energy += diffused_E
                neigh.energy -= diffused_E
                # updates temperatures
                cell._temperature_update(cell.energy)
                neigh._temperature_update(neigh.energy)
                # updates energy states distribution (Boltzmann)
                cell.species_energy_states = cell._calculate_species_energy_states()
                neigh.species_energy_states = neigh._calculate_species_energy_states()
            else:
                # forcing the solar particle to move onto the next cell
                # put the same formula from above if want to allow it staying in the same place
                # (but do not compute anything of the rest, for it is no neighbor!)
                log_weight = 0
            
            weight_list.append(log_weight)
            
        selected_neigh = random.choices(cell.neighbors, weights = weight_list)[-1]
        if cell.has_particle:
            selected_neigh.has_particle = True
            # selected_neigh.is_source = True
            cell.has_particle = False
    
    rules = [excitation, emission, diffusion]

    def __init__(self, state, rules = rules, subdomain = cube, device = None):
        self.state = np.array(state)
        self.shape = self.state.shape
        self.subdomain = subdomain
        self.rules = rules
        self.active_cells = []
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if self.device.type == "cpu":
                print("Running on CPU")
            else:
                print("CUDA is available!")
        else:
            self.device = device
            if device.type == "cpu":
                print("Running on CPU")
            else:
                print("CUDA is available!")
    
    def get_neighbors(self, x, y, z):
        neighbors = []
        pos = torch.tensor([x, y, z], dtype=torch.int32, device=self.device)  # Make pos a PyTorch tensor
        directions = torch.tensor(
            [
                [-1, -1, -1], [-1, -1, 0], [-1, -1, 1],
                [-1, 0, -1], [-1, 0, 0], [-1, 0, 1],
                [-1, 1, -1], [-1, 1, 0], [-1, 1, 1],
                [0, -1, -1], [0, -1, 0], [0, -1, 1],
                [0, 0, -1], [0, 0, 0], [0, 0, 1],
                [0, 1, -1], [0, 1, 0], [0, 1, 1],
                [1, -1, -1], [1, -1, 0], [1, -1, 1],
                [1, 0, -1], [1, 0, 0], [1, 0, 1],
                [1, 1, -1], [1, 1, 0], [1, 1, 1],
            ], dtype=torch.int32, device=self.device
        )
        for d in directions:
            neigh_pos = pos + d  # Both pos and d are PyTorch tensors
            neigh_pos_np = neigh_pos.cpu().numpy()  # Convert to NumPy for indexing and condition checks
            if np.all(neigh_pos_np >= 0) and np.all(neigh_pos_np < self.state.shape):
                if self.subdomain(neigh_pos_np[0], neigh_pos_np[1], neigh_pos_np[2], self.shape[0]):
                    neighbors.append(self.state[tuple(neigh_pos_np)])  # Use NumPy indexing
        return neighbors

    def get_values(self):   # method for printing/returning useful values
        # energy and temperature --section--
        energies, spec_energy_states, temperatures = [], [], []
        for x in range(self.shape[0]):
            for y in range(self.shape[1]):
                for z in range(self.shape[2]):
                    energies.append(self.state[x, y, z].energy)
                    temperatures.append(self.state[x, y, z].T)
                    spec_energy_states.append(self.state[x, y, z].species_energy_states)
        
        N = len(energies)
        #   -> energy [eV]
        avg_E = np.mean(np.array(energies))
        σ_E = np.sqrt((1 / N) * np.sum(np.square(energies - np.ones(N) * avg_E)))
        γ_E = (1 / N) * np.sum(np.power((energies - np.ones(N) * avg_E) / σ_E, 3))
        #   -> temperature [K]
        avg_T = np.mean(np.array(temperatures))
        σ_T = np.sqrt((1 / N) * np.sum(np.square(temperatures - np.ones(N) * avg_T)))
        γ_T = (1 / N) * np.sum(np.power((temperatures - np.ones(N) * avg_T) / σ_T, 3))
        
        # energy level states --section--
        avg_spec_energy_states = {}
        main_keys = spec_energy_states[0].keys()
        for key in main_keys:
            # extracts subdictionaries
            all_values_for_species = [s.get(key) for s in spec_energy_states]
            avg_subkey_values = {}

            subkeys = all_values_for_species[0].keys()
            for subkey in subkeys:
                values_for_subkey = [s.get(subkey) for s in all_values_for_species]
                avg_subkey_values[subkey] = np.mean(values_for_subkey).item()

            avg_spec_energy_states[key] = avg_subkey_values
        
        # display values
        print(f"""
        <E>     : {avg_E:.4e} eV
        σ(E)    : {σ_E:.4e} eV
        γ(E)    : {γ_E:.4e} eV
        <T>     : {avg_T:.4e} K
        σ(T)    : {σ_T:.4e} K
        γ(T)    : {γ_T:.4e} K
        <state distribution>\n{avg_spec_energy_states}
        """)
        
        # if need be de-comment this
        #return avg_E, σ_E, γ_E, avg_T, σ_T, γ_T, avg_spec_energy_states

    def next_state(self):
        
        stream1 = torch.cuda.Stream()
        stream2 = torch.cuda.Stream()
        stream3 = torch.cuda.Stream()
        
        # Iterate over the grid
        for x in range(self.shape[0]):
            for y in range(self.shape[1]):
                for z in range(self.shape[2]):

                    # Dispatch the rules to different streams
                    with torch.cuda.stream(stream1):
                        self.rules[0](self.state[x, y, z])  # Excitation

                    with torch.cuda.stream(stream2):
                        self.rules[1](self.state[x, y, z])  # Emission

                    with torch.cuda.stream(stream3):
                        self.rules[2](self.state[x, y, z])  # Diffusion

                    # Check if the radiative energy is greater than threshold
                    if self.state[x, y, z].radiative_energy > 1e8:
                        self.active_cells.append(self.state[x, y, z].position)

        # Synchronize all streams to ensure all operations are finished
        stream1.synchronize()
        stream2.synchronize()
        stream3.synchronize()

    @staticmethod
    def set_sources(cell, p = .1):  # method called in "initilize()"
        if cell.position[0] == 0 and random.random() <= p:
            cell.is_source = True
    
    def initialize(self):   # sets cell attributes right
        for i in range(self.shape[0]):
            for j in range(self.shape[1]):
                for k in range(self.shape[2]):
                    self.state[i, j, k].neighbors = self.get_neighbors(i, j, k)
                    # self.state[i, j, k].nord_neighs = self.get_nord_neighs(i, j, k)
                    self.set_sources(self.state[i, j, k])

    def to_tensor(self, device=None):
        if device is None:
            device = self.device  # Default to self.device
            
        # print(f"Active cells before to_tensor: {self.active_cells}")

        shape = self.shape
        tensor = torch.zeros(shape, dtype=torch.float32, device=device)
        active_cells_tensor = torch.zeros(shape, dtype=torch.bool, device=device)  # New tensor for active_cells

        # Fill active_cells_tensor with False initially
        active_cells_tensor.fill_(False)

        # Assuming 'self.active_cells' is a list of (i, j, k) positions of active cells
        for (i, j, k) in self.active_cells:  # Populate active cells tensor
            if 0 <= i < shape[0] and 0 <= j < shape[1] and 0 <= k < shape[2]:  # Ensure the index is within bounds
                active_cells_tensor[i, j, k] = True

        # Iterate through the state and extract the energy values
        for i in range(shape[0]):
            for j in range(shape[1]):
                for k in range(shape[2]):
                    cell = self.state[i][j][k]
                    if cell:  # Check if the cell exists
                        tensor[i, j, k] = cell.energy  # Assuming 'energy' is a valid attribute

        # Return a dictionary with both the state (energy) and active_cells tensors
        return {
            'state': tensor,
            'active_cells': active_cells_tensor
        }


# creates a matrix having Cell obj's as elements
def initial_state(shape, E_max = 1e15, E_min = 1e12):
    print("Starting initialization")
    # Convert shape to integers for indexing
    shape = [int(dim) for dim in shape]
    
    # Create a nested list to store Cell objects
    state = [[[None for _ in range(shape[2])] 
              for _ in range(shape[1])] 
             for _ in range(shape[0])]
    
    for i in range(shape[0]):
        for j in range(shape[1]):
            for k in range(shape[2]):
                E = random.uniform(E_min, E_max)
                pos = (i, j, k)
                state[i][j][k] = Cell(E, pos)  # Assign a Cell object to the position
                
    return state

if __name__ == "__main__":

    start = time.time()
    
    N = 6

    # Create the initial state
    state = initial_state((N, N, N))  # Creates a matrix

    # Automatically use CUDA if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("Running on CPU")
    else:
        print("CUDA is available!")
    
    aurora = CellularAutomata(state, device=device)  # Pass the device

    # Convert to tensor and interact with the automaton
    aurora.initialize()
    aurora.get_values()
    aurora.next_state()
    print(f"Active cells: {len(aurora.active_cells)}")
    aurora.get_values()
    aurora_tensor = aurora.to_tensor()  # Use the same device
    
    grid_size = (N, N, N)

    plotter = pv.Plotter(off_screen=True, window_size=(1920, 1080))

    # Let's add a larger bounding box to show the whole grid
    grid_bounds = np.array(grid_size) * 0.5  # Make grid bounds visible in the camera's view
    grid_mesh = pv.Cube(center=(N/2, N/2, N/2), x_length=grid_bounds[0], y_length=grid_bounds[1], z_length=grid_bounds[2])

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

    active_cells_tensor = aurora_tensor['active_cells']  # Get the tensor indicating active cells

    # Example usage: finding active cells
    active_cells = torch.nonzero(active_cells_tensor)  # Indices of active cells
    
    # print(f"Active cells found: {len(active_cells)}")

    grid_mesh = pv.Cube(
        center=(grid_size[0] / 2, grid_size[1] / 2, grid_size[2] / 2),  # Center based on grid size
        x_length=grid_size[0],  # Adaptive length
        y_length=grid_size[1],  # Adaptive width
        z_length=grid_size[2]   # Adaptive height
    )

    # Add the grid mesh to the plotter
    plotter.add_mesh(grid_mesh, color="lightgray", show_edges=True, opacity=0)
    
    active_cell_meshes = []

    # List to save all frames
    frames = []

    for i in range(1):  # Iterate to create multiple frames
        print(f"Still alive at step number {i}")
        aurora.next_state()
        active_cells = torch.nonzero(active_cells_tensor)
        # print(f"Active cells found: {len(active_cells)}")
        meshes = []
        for index in active_cells:
            center = index.cpu().numpy().astype(float)
            cube = pv.Cube(center=center, x_length=0.5, y_length=0.5, z_length=0.5)
            meshes.append(cube)
            
        if not meshes:
            print(f"No meshes created at step {i}.")  # Debug print
            continue

        # Combine the meshes into a single mesh object
        if meshes:
            combined_mesh = meshes[0]
            for mesh in meshes[1:]:
                combined_mesh = combined_mesh.merge(mesh)

            # Remove previous active cell meshes
            for mesh_actor in active_cell_meshes:
                plotter.remove_actor(mesh_actor)

            # Add the new combined mesh to the plotter
            active_cell_meshes = [plotter.add_mesh(combined_mesh, color="magenta", show_edges=True, opacity=0.3)]

            # Update the plot for the current state
            plotter.render()

            # Capture the current frame for video output
            img = plotter.screenshot()
            print(f"Captured frame {i + 1}")
            frames.append(img)

        # Process events to allow window updates
        plotter.iren.process_events()

    # Save the captured frames as a video
    if frames:
        imageio.mimsave('output_video.mp4', frames, fps=24)
        print("Video saved successfully!")
    else:
        print("No frames to save. Please check the frame capture logic.")
        
    print(f"With stream it took {time.time() - start} seconds")