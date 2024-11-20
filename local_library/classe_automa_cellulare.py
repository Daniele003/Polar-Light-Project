import os
import random
import numpy as np

class cell:
    """
    Represents a single cell in the cellular automata.

    Attributes:
        value (float): The value of the cell, which can be used to represent its state.

    Methods:
        is_active(): Returns True if the cell is active (i.e., its value is non-zero), False otherwise.
        __str__(): Returns a string representation of the cell's value.
    """
    def __init__(self, value):
        self.value = value

    def is_active(self):
        return bool(self.value)

    def __str__(self):
        return str(self.value)

class cellular_auomata_3D:
    """
    Represents a 3D cellular automata.

    Attributes:
        state (numpy.ndarray): The current state of the cellular automata, where each element is a cell object.
        active_cells (list): A list of the coordinates of the currently active cells.
        rules (list): A list of functions that define the rules for updating the state of the cells.
        domain (function): A function that defines the geometry of the simulation space.
        echo (bool): If True, prints a warning when the domain admits out-of-bound coordinates.

    Methods:
        get_neighborhood_coords(x, y, z): Returns a dictionary of the coordinates of the neighboring cells of the cell at (x, y, z).
        apply_rules(x, y, z, near=None): Applies the rules in the rules list to the cell at (x, y, z) and updates the next state.
        next_state(reduced=False): Computes the next state of the cellular automata and updates the state attribute.
        __str__(): Returns a string representation of the current state of the cellular automata.
    """
    def __init__(
        self,
        state_matrix,
        lista_celle_attive,
        rules_list,
        simulation_space_geometry=lambda x, y, z: x**2 + y**2 + z**2 <= 10**2,
        avvisi=False,
    ):
        self.state = state_matrix
        self.active_cells = lista_celle_attive
        self.rules = rules_list
        self.domain = simulation_space_geometry  # use this lamba function to check if you should simulate the cell or not. (the default geometry is a sphere with radius 10 centered in 0,0,0 so there is just a half quarter of the sphere that is inside the matrix).
        self.echo = avvisi

    def get_neighborhood_coords(self, x, y, z):
        """
        Computes the coordinates of the neighboring cells of the cell at (x, y, z).

        Args:
            x (int): The x-coordinate of the cell.
            y (int): The y-coordinate of the cell.
            z (int): The z-coordinate of the cell.

        Returns:
            dict: A dictionary where the keys are the relative coordinates of the neighboring cells and the values are their absolute coordinates.
        """
        neighbours = {}
        pos = np.array([x, y, z])
        out_positions = []
        changes = np.array([
            [-1, -1, -1], [-1, -1, 0], [-1, -1, 1], [-1, 0, -1], [-1, 0, 0], [-1, 0, 1],
            [-1, 1, -1], [-1, 1, 0], [-1, 1, 1], [0, -1, -1], [0, -1, 0], [0, -1, 1],
            [0, 0, -1], [0, 0, 0], [0, 0, 1], [0, 1, -1], [0, 1, 0], [0, 1, 1],
            [1, -1, -1], [1, -1, 0], [1, -1, 1], [1, 0, -1], [1, 0, 0], [1, 0, 1],
            [1, 1, -1], [1, 1, 0], [1, 1, 1]
        ])
        for v in changes:
            target = pos + v
            if self.domain(target[0], target[1], target[2]):
                if np.all(target >= 0) and np.all(target < self.state.shape):  # check that the cell is present in the matrix and not out of bounds
                    neighbours[str(v)] = target  # using a dictionary allows for the insertion of directional rules as well
                else:
                    out_positions.append(target)
        if self.echo:
            print("WARNING: the domain admit (" + str(out_positions) + ") out of bound for the state matrix!")
            if not input("press enter to clear ... "):
                os.system("cls")
        return neighbours

    def apply_rules(self, x, y, z, near=None):
        """
        Applies the rules in the rules list to the cell at (x, y, z) and updates the next state.

        Args:
            x (int): The x-coordinate of the cell.
            y (int): The y-coordinate of the cell.
            z (int): The z-coordinate of the cell.
            near (dict, optional): A dictionary of the coordinates of the neighboring cells. If not provided, it will be computed using get_neighborhood_coords().

        Notes:
            Each rule in the rules list must be a function that takes the current cell and its neighborhood as parameters and returns the updated cell.
            The rules are applied in the order they are listed.
            The list of active cells is updated accordingly.
        """
        if near is None:
            near = self.get_neighborhood_coords(x=x, y=y, z=z)  # save the list of neighbors
        for rule in self.rules:  # apply the rules in the order they are listed
            self.nextstate[x][y][z] = rule(self.state[x][y][z], near)
        # update the list of active cells
        if self.nextstate[x][y][z].is_active() and (x, y, z) not in self.active_cells:
            self.active_cells.append((x, y, z))
        elif (not self.nextstate[x][y][z].is_active()) and (x, y, z) in self.active_cells:
            self.active_cells = list(filter(lambda w: w != (x, y, z), self.active_cells))

    def next_state(self, reduced=False):
        """
        Computes the next state of the cellular automata and updates the state attribute.

        Args:
            reduced (bool, optional): If True, only the cells in the active_cells list and their neighbors are updated. If False, the entire state matrix is updated.

        Returns:
            numpy.ndarray: The next state of the cellular automata.
        """
        self.nextstate = self.state.copy()  # this is a fundamental step to avoid that the modification of a cell affects the others between one simulation and the next
        if reduced:
            already_done = []
            for X, Y, Z in self.active_cells:
                around = self.get_neighborhood_coords(x=X, y=Y, z=Z)
                around[str(np.array((0, 0, 0)))] = np.array((X, Y, Z))
                # simulate the active cell and its neighbors to allow propagation
                for x, y, z in around.values():
                    if self.domain(x, y, z) and (x, y, z) not in already_done:
                        self.apply_rules(x, y, z)
                    already_done.append((x, y, z))
        else:
            for x in range(len(self.state)):
                for y in range(len(self.state[x])):
                    for z in range(len(self.state[x][y])):
                        if self.domain(x, y, z):
                            self.apply_rules(x, y, z)
        self.state = self.nextstate
        return self.nextstate

    def __str__(self):
        """
        Returns a string representation of the current state of the cellular automata.

        The representation is a 2D projection of the 3D state matrix, where each row represents a slice along the x-axis.
        """
        matrix_2d_projection = []
        for i, p in enumerate(self.state):
            rows = [f"x={i}:"]
            for row in p:
                rows.append(" ".join(str(item) for item in row))
            matrix_2d_projection.append("\n".join(rows))
        return "\n\n".join(matrix_2d_projection)

if __name__ == "__main__":
    # INITIALIZATION
    space_dim = 5
    initial_state = np.empty(shape=(space_dim, space_dim, space_dim), dtype=cell)
    for a in range(len(initial_state)):
        for b in range(len(initial_state[a])):
            for c in range(len(initial_state[a][b])):
                initial_state[a][b][c] = cell(random.random())
    aurora = cellular_auomata_3D(
        state_matrix=initial_state, lista_celle_attive=[], rules_list=[]
    )  # creating the aurora cellular automata
    print(aurora)  # TEST visualizzazione stato
    if not input("press enter to clear ... "):
        os.system("cls")
    # TEST NEIGHBORHOOD
    print(aurora.get_neighborhood_coords(3, 3, 3))
    print(aurora.get_neighborhood_coords(0, 0, 0))
    print(aurora.get_neighborhood_coords(-3, -3, -3))
    if not input("press enter to clear ... "):
        os.system("cls")
