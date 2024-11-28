import torch
import random

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

kB = 8.617 * 10**(-5)  # Boltzmann constant [eV/K]
t_step = 0.02
K = 1
A = 1e-15

N = 3
D, H, W = N, N, N

energy = torch.normal(mean=0.038, std=0.003, size=(D, H, W), device=device, dtype=torch.float32)
temperature = torch.normal(mean=293,  std=2, size=(D, H, W), device=device, dtype=torch.float32)
numerosity = torch.ones((D, H, W), device=device, dtype=torch.float32)
radiative_energy = torch.zeros((D, H, W), device=device, dtype=torch.float32)
is_source = torch.zeros((D, H, W), device=device, dtype=torch.float32)
has_particle = torch.zeros((D, H, W), device=device, dtype=torch.float32)

for i in range(N):      # Need to augment
    x = random.randint(0, N-1)
    y = random.randint(0, N-1)
    is_source[x, y, N-1] = 1.0

def excitation(i, j, k, energy, temperature, is_source, has_particle):
    p = 0.7
    # Ensure that indices i, j, k are integers and valid for tensor indexing
    if is_source[i, j, k] == 1.0 and random.random() <= p:
        energy[i, j, k] += 0.05  # Increase energy
        has_particle[i, j, k] = 1.0  # Set the particle flag
        # Update the temperature based on the energy
        temperature[i, j, k] = (2 * energy[i, j, k]) / (3 * kB)

def emission(i, j, k, energy, temperature, radiative_energy):
    t = torch.tensor(0.02, device=device, dtype=torch.float32)
    m = 1
    # Only allow emission if energy is greater than a threshold
    if energy[i, j, k] > 0.04:
        radiative_energy[i, j, k] = energy[i, j, k] * (1 - torch.exp(-m * t))
        energy[i, j, k] -= radiative_energy[i, j, k]  # Decrease energy after emission
        temperature[i, j, k] = (2 * energy[i, j, k]) / (3 * kB)  # Recalculate temperature after emission

def get_neighbors(i, j, k, tensor, range_1=1):
    neighbors = []
    D, H, W = tensor.shape

    # Iterate through the neighbors in the range (±1 in all directions, customizable)
    for di in range(-range_1, range_1 + 1):
        for dj in range(-range_1, range_1 + 1):
            for dk in range(-range_1, range_1 + 1):
                if di == 0 and dj == 0 and dk == 0:  # Skip the center cell
                    continue
                ni, nj, nk = i + di, j + dj, k + dk
                if 0 <= ni < D and 0 <= nj < H and 0 <= nk < W:
                    neighbors.append((ni, nj, nk))
    
    return neighbors

def diffusion(i, j, k, energy, temperature, has_particle):
    # Get the neighbors of the current cell
    neighbors = get_neighbors(i, j, k, energy)

    weight_list = []
    for (ni, nj, nk) in neighbors:
        # Calculate the vector pointing from the current cell to the neighbor
        pointer = torch.tensor([ni - i, nj - j, nk - k], device=device, dtype=torch.float32)
        B_field_lines = torch.tensor([0, 1, 0], device=device, dtype=torch.float32)

        # Avoid division by zero
        norm_pointer = pointer.norm()
        if norm_pointer != 0:
            # Calculate weight based on magnetic field lines (assuming a specific magnetic field)
            weight = (pointer @ B_field_lines).abs() + 1 * 0.5

            # Temperature gradient calculation
            T_grad = (temperature[nj, nk] - temperature[j, k]) / norm_pointer
            q = -K * weight * T_grad  # Heat flux (diffusion rate)
            diffused_E = q * A * t_step  # Diffused energy

            # Ensure diffused_E is a scalar
            if diffused_E.dim() > 0:
                # If it's a tensor with more than one element, we need to reduce it
                diffused_E = diffused_E.sum().item()  # Take sum of all elements to get a scalar value

            # Update energy and temperature
            energy[i, j, k] += diffused_E
            energy[ni, nj, nk] -= diffused_E

            # Update the temperatures (assuming a temperature update method)
            temperature[i, j, k] = (2 * energy[i, j, k]) / (3 * kB)
            temperature[ni, nj, nk] = (2 * energy[ni, nj, nk]) / (3 * kB)

            # Update particle presence
            if has_particle[i, j, k] == 1:
                has_particle[ni, nj, nk] = 1
                has_particle[i, j, k] = 0

            weight_list.append(weight)

    # Select the next neighbor with a weighted probability
    if len(weight_list) > 0:
        selected_neigh = random.choices(neighbors, weights=weight_list, k=1)[0]
        ni, nj, nk = selected_neigh
        if has_particle[i, j, k] == 1:
            has_particle[ni, nj, nk] = 1
            has_particle[i, j, k] = 0

for step in range (5):
    for i in range(D):
        for j in range(H):
            for k in range(W):
                excitation(i, j, k, energy, temperature, is_source, has_particle)
                emission(i, j, k, energy, temperature, radiative_energy)
                diffusion(i, j, k, energy, temperature, has_particle)
    print(f"Step {step + 1}")
    step += 1
            
print(energy, temperature, radiative_energy)