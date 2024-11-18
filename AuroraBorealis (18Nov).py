import numpy as np
import random

# particles' allowed states
N = 0   # ground state / no energy
E1 = 1  # low energy
E2 = 2  # high energy

# class for the atmospheric particles
class Particle:
    # [type, energy_level] -> [absorption, emission]
    # !!! absorbtion coeff. assumed equal to a random value
    default_coefficients = {
        ('O', N): (0.25, 0),
        ('O', E1): (0.25, 0.06505),
        ('O', E2): (0, 0.81314),
        ('N', N): (0.25, 0),
        ('N', E1): (0.25, 0.00488),
        ('N', E2): (0, 0.06505),
        ('N2', N): (0.25, 0),
        ('N2', E1): (0.25, 0.00244),
        ('N2', E2): (0, 0.04879)
    }
    """O2 particles excluded for they couse troubles later and are not
        so relevant anyway. If they are to be included, then add:
        ('O2', N): (0.25, 0),
        ('O2', E1): (0, 0.00065)
    """
    
    def __init__(self, particle_type, energy_level):
        # Initializization
        self.particle_type = particle_type
        self.energy_level = energy_level
        
        # Proper values check
        if (particle_type, energy_level) not in Particle.default_coefficients:
            raise ValueError(f"Particle type '{particle_type}' and energy level {energy_level} combination not allowed.")
        
        # Sets absorption and emission probabilities
        self.absorption, self.emission = Particle.default_coefficients[(particle_type, energy_level)]

    @staticmethod
    # when we need to generate a random particle
    def random_particle():
        particle_types = ['O', 'N', 'N2']   # (and possibly O2)
        energy_level = random.randint(0, 2)  # three energy levels
        particle_type = random.choice(particle_types)
        return Particle(particle_type, energy_level)

# generates a random grid
def initialize_matrix(grid_dim):
    matrix = np.empty(grid_dim, dtype=object)
    for i in range(grid_dim[0]):
        for j in range(grid_dim[1]):
            for k in range(grid_dim[2]):
                # puts a random particle each cell
                matrix[i, j, k] = Particle.random_particle()
    return matrix

# creates a solar wind field
def solar_wind(grid):
    radiation = np.random.randint(0, 2, (grid_dim))
    return radiation

# evolution of the grid
def evolution(grid, radiation):
    for x in grid_dim[0]:
        for y in grid_dim[1]:
            for z in grid_dim[2]:
                p = (x, y, z)
                if grid[p].assorbtion > random.random():
                    # check of the boundary conditions
                    # change particle's energy level...
                    pass
                elif grid[p].emission > random.random():
                    # check of the boundary conditions
                    # change particle's energy level...
                    pass
                else:
                    # other things may be put here
                    pass
    return grid # this is updated


if __name__ == "__main__":
    grid_dim = (100, 100, 100)
    grid = initialize_matrix(grid_dim)
    # down there follows the rest







        