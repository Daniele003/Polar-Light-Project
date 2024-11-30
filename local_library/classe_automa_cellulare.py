import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

"""
This class implements a 3D cellular automaton.  It simulates the evolution of a 3D grid 
where each cell's state changes based on its neighbors' states and a set of predefined rules.
"""
class CellularAutomata3D:
    """
    Initializes the 3D cellular automaton.

    Args:
        state_matrix (numpy.ndarray): A 3D NumPy array representing the initial state of the automaton. 
                                      Each element represents a cell's state.
        lista_celle_attive (list): A list of coordinates (tuples) representing initially active cells.
        rules_list (list): A list of functions defining the rules governing cell state transitions.
                           Each function takes the current cell state (value) and its neighbors' coordinates dictionary as input.
        simulation_space_geometry (callable, optional): A function that defines the simulation space. 
                                                        It takes three coordinates (x, y, z) as input and 
                                                        returns True if the point is within the simulation space, 
                                                        False otherwise. Defaults to a sphere with radius 10.
        avvisi (bool, optional): If True, prints warnings for out-of-bounds positions. Defaults to False.

    """
    def __init__(
        self,
        state_matrix,
        lista_celle_attive,
        rules_list,
        simulation_space_geometry=lambda x, y, z: x**2 + y**2 + z**2 <= 10**2,
        avvisi=False,
    ):
        self.state = state_matrix  # 3D array representing the current state of the automaton
        self.active_cells = lista_celle_attive # List of coordinates of active cells
        self.rules = rules_list  # List of rule functions
        self.domain = simulation_space_geometry # Function defining the simulation space
        self.echo = avvisi  # Flag to enable/disable warnings

    """
    Checks if a cell is active based on its value.

    Args:
        cell_value (any): The value of the cell.

    Returns:
        bool: True if the cell is active, False otherwise.  An active cell is defined as having a non-zero value.
    """
    def is_active(self, cell_value):
        return bool(cell_value)

    """
    Gets the coordinates of the neighbors of a given cell.

    Args:
        x (int): The x-coordinate of the cell.
        y (int): The y-coordinate of the cell.
        z (int): The z-coordinate of the cell.

    Returns:
        dict: A dictionary where keys are the relative coordinates of neighbors (as strings) and 
              values are their absolute coordinates (as NumPy arrays).  Returns an empty dictionary if no neighbors are found.

    """
    def get_neighborhood_coords(self, x, y, z):
        neighbours = {}  # Dictionary to store neighbor coordinates
        pos = np.array([x, y, z])  # Current cell coordinates as a NumPy array
        out_positions = []  # List to store out-of-bounds neighbor coordinates

        # Array of coordinate changes to get neighbors (all 27 neighbors including the cell itself)
        changes = np.array(
            [
                [-1, -1, -1], [-1, -1, 0], [-1, -1, 1],
                [-1, 0, -1], [-1, 0, 0], [-1, 0, 1],
                [-1, 1, -1], [-1, 1, 0], [-1, 1, 1],
                [0, -1, -1], [0, -1, 0], [0, -1, 1],
                [0, 0, -1], [0, 0, 1],
                [0, 1, -1], [0, 1, 0], [0, 1, 1],
                [1, -1, -1], [1, -1, 0], [1, -1, 1],
                [1, 0, -1], [1, 0, 0], [1, 0, 1],
                [1, 1, -1], [1, 1, 0], [1, 1, 1],
            ]
        )

        for v in changes:
            target = pos + v  # Calculate the coordinates of a potential neighbor
            v1,v2,v3 = v
            if self.domain(target[0], target[1], target[2]): # Check if the neighbor is within the simulation domain
                if np.all(target >= 0) and np.all(target < self.state.shape): # Check if the neighbor is within the grid boundaries
                    neighbours[(v1,v2,v3)] = target  # Add neighbor coordinates to the dictionary
                else:
                    out_positions.append(target)  # Add out-of-bounds neighbor coordinates to the list

        # Print a warning if out-of-bounds positions are found and the echo flag is set
        if self.echo and out_positions:
            print(
                "WARNING: the domain admits the following out-of-bounds positions: "
                + str(out_positions)
            )
            if not input("Press enter to clear ... "):
                os.system("cls")

        return neighbours

    """
    Applies the rules to update the state of a cell.

    Args:
        x (int): The x-coordinate of the cell.
        y (int): The y-coordinate of the cell.
        z (int): The z-coordinate of the cell.
        near (dict, optional): A dictionary of neighbor coordinates. If None, it will be calculated. Defaults to None.
    """
    def apply_rules(self, x, y, z, near=None):
        if near is None:
            near = self.get_neighborhood_coords(x=x, y=y, z=z)  # Get neighbor coordinates if not provided

        # Apply each rule in the rules list
        for rule in self.rules:
            self.nextstate[x][y][z] += rule(self, self.state[x][y][z], near)  # Apply the rule and update the next state

        # Update the list of active cells
        active = self.is_active(self.nextstate[x][y][z])
        if active and (x, y, z) not in self.active_cells:
            self.active_cells.append((x, y, z))
        elif not active and (x, y, z) in self.active_cells:
            self.active_cells = list(filter(lambda w: w != (x, y, z), self.active_cells))

    """
    Calculates the next state of the automaton.

    Args:
        reduced (bool, optional): If True, only updates cells in the neighborhood of active cells. Defaults to False.

    Returns:
        numpy.ndarray: The next state of the automaton.
    """
    def next_state(self, reduced=False, automerge=False):
        # UTILIZZARE LA REDUCED MODE SOLO SE LE REGOLE NON NASCONDONO CONDIZIONI DI RINASCITA
        self.nextstate = self.state.copy()  # Create a copy of the current state to store the next state

        if reduced:  # Optimized update: only update cells around active cells
            already_done = []  # Keep track of cells that have already been updated
            for X, Y, Z in self.active_cells:
                around = self.get_neighborhood_coords(x=X, y=Y, z=Z)  # Get neighbors of active cells
                around[(0, 0, 0)] = np.array((X, Y, Z))  # Include the active cell itself

                for x, y, z in around.values():  # Iterate over neighbors
                    if self.domain(x, y, z) and (x, y, z) not in already_done:
                        self.apply_rules(x, y, z)  # Apply rules to each neighbor
                    already_done.append((x, y, z))  # Mark cell as updated
        else:  # Full update: update all cells in the simulation space
            for x in range(len(self.state)):
                for y in range(len(self.state[x])):
                    for z in range(len(self.state[x][y])):
                        if self.domain(x, y, z):
                            self.apply_rules(x, y, z)  # Apply rules to each cell

        if automerge:
            self.state = self.nextstate  # Update the current state with the next state
        return self.nextstate

    """
    Returns a 2D projection of the 3D state matrix as a string.

    Returns:
        str: A string representation of the automaton's state.
    """
    def __str__(self):
        matrix_2d_projection = []
        for i, p in enumerate(self.state):
            rows = [f"x={i}:"]
            for row in p:
                rows.append(" ".join(str(item) for item in row))
            matrix_2d_projection.append("\n".join(rows))
        return "\n\n".join(matrix_2d_projection)


if __name__ == "__main__":
    space_dim = 5
    initial_state = np.random.randint(0, 10, size=(space_dim, space_dim, space_dim))

    aurora = CellularAutomata3D(
        state_matrix=initial_state, lista_celle_attive=[], rules_list=[]
    )

    print(aurora)

    if not input("Press enter to clear ... "):
        os.system("cls")

    print(aurora.get_neighborhood_coords(3, 3, 3))
    print(aurora.get_neighborhood_coords(0, 0, 0))
    print(aurora.get_neighborhood_coords(-3, -3, -3))

    if not input("Press enter to clear ... "):
        os.system("cls")


    """
    Example rule: A cell becomes active if it has one or fewer active neighbors.
    """
    def rule_example(self, cell, neighbors):
        active_neighbors = sum(
            1 for n1, n2, n3 in neighbors.values() if automaton.is_active(automaton.state[n1, n2, n3])
        )
        if automaton.is_active(cell):
            return -1  # Deactivate the cell if it's already active
        else:
            return int(active_neighbors <= 1)  # Activate the cell if it has 1 or fewer active neighbors
    
    def rule_example1(self, cell, neighbors):
        d = (0,0,1)
        if d in neighbors.keys():
            x,y,z = neighbors[d]
            return self.state[x,y,z]-cell
        else:
            return -cell


    dimension = 11
    initial_state = np.zeros(shape=[dimension] * 3)
    r = dimension // 2

    a = [(r, r, r)]  # Initial active cell at the center
    for x, y, z in a:
        initial_state[x][y][z] = 1

    automaton = CellularAutomata3D(
        state_matrix=initial_state,
        lista_celle_attive=a,
        rules_list=[rule_example1,rule_example],
        simulation_space_geometry=lambda x1, x2, x3: (x1 - r) ** 2 + (x2 - r) ** 2 + (x3 - r) ** 2 <= r ** 2,
    )

    """
    Update function for the animation.  This function is called repeatedly by FuncAnimation to update the plot.
    """
    def update(frame):
        if frame%2==0:
            automaton.state = automaton.next_state(reduced=False, automerge=False)
        else:
            automaton.next_state(reduced=False, automerge=True)
        plt.cla()  # Clear the previous plot

        # Sum the layers to create a 2D representation for display
        state_2d = np.sum([[[cell for cell in row] for row in layer] for layer in automaton.state], axis=0)
        os.system("cls")
        print("frame:", frame, "\n", state_2d)  # Print the current state

        plt.imshow(state_2d, cmap='hot')  # Display the 2D representation using a heatmap
        plt.title(f'Time Step: {frame}')  # Set the title
        plt.axis('off')  # Turn off the axes

    fig = plt.figure()  # Create a figure for the animation

    # Create the animation using FuncAnimation
    ani = FuncAnimation(fig, update, frames=50, interval=200) 
    plt.show()  # Show the animation
