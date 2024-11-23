import os
import random
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


class Cell:
    """
    Represents a single cell in the cellular automaton.

    Attributes:
        value (float): The value of the cell, which can be used to determine its state (active or inactive).

    Methods:
        is_active(): Returns True if the cell is considered active (non-zero value).
        __str__(): Returns a string representation of the cell's value.
    """

    def __init__(self, value):
        """
        Initializes the cell with a given value.

        Args:
            value (any): The initial value of the cell.
        """
        self.value = value

    def is_active(self):
        """
        Checks if the cell is active.

        Returns:
            bool: True if the cell's value is non-zero, otherwise False.
        """
        return bool(self.value)

    def __str__(self):
        """
        Returns a string representation of the cell.

        Returns:
            str: The string representation of the cell's value.
        """
        return str(self.value)


class CellularAutomata3D:
    """
    Represents a 3D cellular automaton.

    Attributes:
        state (np.ndarray): A 3D numpy array representing the current state of the automaton.
        active_cells (list): A list of tuples representing the coordinates of active cells.
        rules (list): A list of functions representing the rules for cell state transitions.
                      these function must take as first parameter the cell, and as second parameter
                      the dictionary of neighbours positions, where the keys are strings that represents
                      the relative position around the cell and the value is a np.array with the coords
                      (e.g. (left and behind neighbour of cell in (3,3,3)):
                      {'[0,-1,0]': np.array([3,2,3]), '[-1,0,0]': np.array([2,3,3]), ...}).
        domain (function): A lambda function defining the geometric constraints for cell simulation.
        echo (bool): A flag indicating whether to print warnings for out-of-bounds coordinates.

    Methods:
        get_neighborhood_coords(x, y, z): Returns the coordinates of neighboring cells.
        apply_rules(x, y, z, near=None): Applies the defined rules to the cell at (x, y, z).
        next_state(reduced=False): Computes the next state of the cellular automaton.
        __str__(): Returns a string representation of the current state of the automaton.
    """

    def __init__(
        self,
        state_matrix,
        lista_celle_attive,
        rules_list,
        simulation_space_geometry=lambda x, y, z: x**2 + y**2 + z**2 <= 10**2,
        avvisi=False,
    ):
        """
        Initializes the cellular automaton with the provided state, active cells, and rules.

        Args:
            state_matrix (np.ndarray): The initial state of the automaton as a 3D numpy array of Cell objects.
            lista_celle_attive (list): A list of tuples representing the coordinates of initially active cells.
            rules_list (list): A list of functions that define the rules for cell state transitions.
            simulation_space_geometry (function): A lambda function to define the simulation space geometry.
            avvisi (bool): A flag to enable or disable warning messages for out-of-bounds coordinates.
        """
        self.state = state_matrix
        self.active_cells = lista_celle_attive
        self.rules = rules_list
        self.domain = simulation_space_geometry  # Geometry function to determine if a cell should be simulated
        self.echo = avvisi  # Flag for printing warnings

    def get_neighborhood_coords(self, x, y, z):
        """
        Retrieves the coordinates of neighboring cells around a given cell.

        Args:
            x (int): The x-coordinate of the target cell.
            y (int): The y-coordinate of the target cell.
            z (int): The z-coordinate of the target cell.

        Returns:
            dict: A dictionary mapping the relative position of each neighbor to its absolute coordinates.
        """
        neighbours = {}
        pos = np.array([x, y, z])  # Current cell position
        out_positions = []  # List to track out-of-bounds positions
        changes = np.array(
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
            ]
        )

        # Iterate through all possible neighbor positions
        for v in changes:
            target = pos + v  # Calculate target position
            if self.domain(target[0], target[1], target[2]):  # Check if within simulation domain
                if np.all(target >= 0) and np.all(target < self.state.shape):  # Ensure within bounds of state matrix
                    neighbours[str(v)] = target  # Store valid neighbor position
                else:
                    out_positions.append(target)  # Track out-of-bounds positions

        # Print warnings if out-of-bounds positions exist
        if self.echo and out_positions:
            print(
                "WARNING: the domain admits the following out-of-bounds positions: "
                + str(out_positions)
            )
            if not input("Press enter to clear ... "):
                os.system("cls")  # Clear the console

        return neighbours

    def apply_rules(self, x, y, z, near=None):
        """
        Applies the defined rules to the cell at the specified coordinates.

        Args:
            x (int): The x-coordinate of the target cell.
            y (int): The y-coordinate of the target cell.
            z (int): The z-coordinate of the target cell.
            near (dict, optional): A dictionary of neighboring coordinates. If None, neighbors will be retrieved.
        """
        if near is None:
            near = self.get_neighborhood_coords(x=x, y=y, z=z)  # Get neighboring cell coordinates
        
        # Apply each rule in the defined order
        for rule in self.rules:
            self.nextstate[x][y][z] = rule(self.state[x][y][z], near)

        # Update the list of active cells based on the new state
        if self.nextstate[x][y][z].is_active() and (x, y, z) not in self.active_cells:
            self.active_cells.append((x, y, z))  # Add to active cells if it becomes active
        elif not self.nextstate[x][y][z].is_active() and (x, y, z) in self.active_cells:
            self.active_cells = list(filter(lambda w: w != (x, y, z), self.active_cells))  # Remove from active cells if it becomes inactive

    def next_state(self, reduced=False):
        """
        Computes the next state of the cellular automaton.

        Args:
            reduced (bool): If True, only active cells and their neighbors are processed; otherwise, all cells are processed.

        Returns:
            np.ndarray: The next state of the cellular automaton as a 3D numpy array. Notice that in any case the actual state
                        will be replaced by the new one.
        """
        self.nextstate = self.state.copy()  # Create a copy of the current state for updates
        if reduced:
            already_done = []  # Track already processed cells
            for X, Y, Z in self.active_cells:
                around = self.get_neighborhood_coords(x=X, y=Y, z=Z)  # Get neighbors of active cells
                around[str(np.array((0, 0, 0)))] = np.array((X, Y, Z))  # Include the active cell itself
                
                # Simulate the active cell and its neighbors
                for x, y, z in around.values():
                    if self.domain(x, y, z) and (x, y, z) not in already_done:
                        self.apply_rules(x, y, z)  # Apply rules to each valid neighbor
                    already_done.append((x, y, z))  # Mark as processed
        else:
            # Process all cells in the state matrix
            for x in range(len(self.state)):
                for y in range(len(self.state[x])):
                    for z in range(len(self.state[x][y])):
                        if self.domain(x, y, z):
                            self.apply_rules(x, y, z)  # Apply rules to each valid cell

        self.state = self.nextstate  # Update the state to the next state
        return self.nextstate

    def __str__(self):
        """
        Returns a string representation of the current state of the cellular automaton.

        Returns:
            str: A formatted string displaying the state of the automaton layer by layer.
        """
        matrix_2d_projection = []
        for i, p in enumerate(self.state):
            rows = [f"x={i}:"]
            for row in p:
                rows.append(" ".join(str(item) for item in row))  # Join cell values in each row
            matrix_2d_projection.append("\n".join(rows))  # Join rows for each layer
        return "\n\n".join(matrix_2d_projection)  # Join layers for final output


if __name__ == "__main__":
    # Initialization of the cellular automaton
    space_dim = 5  # Define the dimensions of the 3D space
    initial_state = np.empty(shape=(space_dim, space_dim, space_dim), dtype=Cell)  # Create an empty 3D array of Cells

    # Populate the initial state with random Cell instances
    for a in range(len(initial_state)):
        for b in range(len(initial_state[a])):
            for c in range(len(initial_state[a][b])):
                initial_state[a][b][c] = Cell(random.random())  # Assign a random value to each cell

    # Create an instance of the CellularAutomata3D class
    aurora = CellularAutomata3D(
        state_matrix=initial_state, lista_celle_attive=[], rules_list=[]
    )

    print(aurora)  # Display the initial state of the automaton

    if not input("Press enter to clear ... "):
        os.system("cls")  # Clear the console

    # Test retrieving neighborhood coordinates
    print(aurora.get_neighborhood_coords(3, 3, 3))  # Get neighbors of a cell in the middle
    print(aurora.get_neighborhood_coords(0, 0, 0))  # Get neighbors of a corner cell
    print(aurora.get_neighborhood_coords(-3, -3, -3))  # Test out-of-bounds coordinates

    if not input("Press enter to clear ... "):
        os.system("cls")  # Clear the console






    # Definizione delle regole di transizione
    def rule_example(cell, neighbors):
        active_neighbors = sum(1 for n1,n2,n3 in neighbors.values() if automaton.state[n1,n2,n3].is_active())
        active_neighbors /= len(neighbors)
        if cell.is_active():
            return Cell(cell.value - active_neighbors)
        else:
            return Cell(cell.value + active_neighbors)

    # Impostazioni iniziali
    dimension = 30  # Dimensione della griglia
    initial_state = np.array([[[Cell(0) for _ in range(dimension)] for _ in range(dimension)] for _ in range(dimension)])
    a = [(dimension//2,dimension//2,dimension//2)] #
    for x,y,z in a:
        initial_state[x][y][z] = Cell(1)  # Inizializzazione delle cellule attive al centro

    # Creazione del modello di automa cellulare
    automaton = CellularAutomata3D(
        state_matrix=initial_state,
        lista_celle_attive=a,
        rules_list=[rule_example],
        simulation_space_geometry=lambda x1,x2,x3: True
    )

    # Funzione per aggiornare l'animazione
    def update(frame):
        automaton.next_state(reduced=True)  # Calcola il prossimo stato
        plt.cla()  # Cancella il grafico precedente

        # Proiezione 2D della terza dimensione
        state_2d = np.sum([[[cell.value for cell in row] for row in layer] for layer in automaton.state], axis=0)
        print("frame:",frame,"\n",state_2d)
        #if not input("Press enter to clear ... "): os.system("cls")  # Clear the console

        # Plot dello stato attuale
        plt.imshow(state_2d, cmap='hot')
        plt.title(f'Time Step: {frame}')
        plt.axis('off')

    # Creazione dell'animazione
    fig = plt.figure()

    ani = FuncAnimation(fig, update, frames=50, interval=200)  # 50 frame, 200 ms di intervallo

    # Visualizzazione dell'animazione
    plt.show()

