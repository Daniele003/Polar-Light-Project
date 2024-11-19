import os
import random
import numpy as np


class cell:
    def __init__(self, value):
        self.value = value

    def is_active(self):
        return bool(self.value)
    
    def __str__(self):
        return str(self.value)


class cellular_auomata_3D:
    def __init__(self, state_matrix, lista_celle_attive, rules_list, simulation_space_geometry=lambda x, y, z: x**2 + y**2 + z**2 <= 10**2, avvisi=False):
        self.state = state_matrix
        self.active_cells = lista_celle_attive
        self.rules = rules_list
        self.domain = simulation_space_geometry  # use this lamba function to check if you should simulate the cell or not. (the default geometry is a sphere with radius 10 centered in 0,0,0 so there is just a half quarter of the sphere that is inside the matrix).
        self.echo = avvisi

    def get_neighborhood_coords(self, x, y, z):
        neighbours = {}
        pos = np.array([x, y, z])
        out_positions = []
        changes = np.array(
            [
                [-1, -1, -1],
                [-1, -1, 0],
                [-1, -1, 1],
                [-1, 0, -1],
                [-1, 0, 0],
                [-1, 0, 1],
                [-1, 1, -1],
                [-1, 1, 0],
                [-1, 1, 1],
                [0, -1, -1],
                [0, -1, 0],
                [0, -1, 1],
                [0, 0, -1],
                [0, 0, 0],
                [0, 0, 1],
                [0, 1, -1],
                [0, 1, 0],
                [0, 1, 1],
                [1, -1, -1],
                [1, -1, 0],
                [1, -1, 1],
                [1, 0, -1],
                [1, 0, 0],
                [1, 0, 1],
                [1, 1, -1],
                [1, 1, 0],
                [1, 1, 1],
            ]
        )
        for v in changes:
            target = pos + v
            if self.domain(target[0], target[1], target[2]):
                if np.all(target >= 0) and np.all(
                    target < self.state.shape
                ):  # controllo che la cella sia presente nella matrice e non sia fuori
                    neighbours[str(v)] = target  # utilizzare un dizionario può permettere di inserire anche regole direzionali
                else:
                    out_positions.append(target)
        if self.echo:
            print("WARNING: the domain admit (" + str(out_positions) + ") out of bound for the state matrix!")
            if not input("press enter to clear ... "): os.system("cls")
        return neighbours

    def apply_rules(self, x, y, z, near=None):
        """
        ogni regola i-esima deve essere una funzione che prende come
        parametri la cella che abbiamo in posizione (x,y,z)e il suo vicinato
        e ritorna la cella con moificata secondo il criterio i-esimo
        questa cosa viene fatta per tutte le rogole nella lista applicandole una volta
        seguendo l'ordine con cui sono inserite nella lista.
        """
        if near == None: near = self.get_neighborhood_coords(x=x, y=y, z=z) # salvo la lista dei vicini
        for rule in self.rules: # applico le regole seguendo l'ordine nella lista
            self.nextstate[x][y][z] = rule(self.state[x][y][z], near)
        # aggiorno la lista delle celle attive
        if self.nextstate[x][y][z].is_active() and (x,y,z) not in self.active_cells:
            self.active_cells.append((x,y,z))
        elif (not self.nextstate[x][y][z].is_active()) and (x,y,z) in self.active_cells:
            self.active_cells = list(filter(lambda w: w != (x,y,z), self.active_cells))

    def next_state(self, save=True, reduced=False):
        self.nextstate = self.state.copy() # passaggio fondamentale per evitare che la modifica di una cella non influisca sulle altre tra una simulazione e l'altra
        if reduced:
            already_done = []
            for X, Y, Z in self.active_cells:
                around = self.get_neighborhood_coords(x=X,y=Y,z=Z)
                #around = {}
                around[str(np.array((0,0,0)))] = np.array((X,Y,Z))
                # simulo la cella attiva e i suoi vicini per consentire la propagazione
                for x,y,z in around.values():
                    if self.domain(x,y,z) and (x,y,z) not in already_done: self.apply_rules(x, y, z)
                    already_done.append((x,y,z))
        else:
            for x in range(len(self.state)):
                for y in range(len(self.state[x])):
                    for z in range(len(self.state[x][y])):
                        if self.domain(x,y,z): self.apply_rules(x, y, z)
        if save:
            self.state = self.nextstate
        return self.nextstate
    
    def __str__(self):
        matrix_2d_projection = []
        for i, p in enumerate(self.state):
            rows = [f"x={i}:"]
            for row in p:
                rows.append(' '.join(str(item) for item in row))
            matrix_2d_projection.append('\n'.join(rows))
        return '\n\n'.join(matrix_2d_projection)



if __name__ == "__main__":
    # INIZIALIZZAZIONE
    space_dim = 5
    initial_state = np.empty(shape=(space_dim,space_dim,space_dim),dtype=cell)
    for a in range(len(initial_state)):
        for b in range(len(initial_state[a])):
            for c in range(len(initial_state[a][b])):
                initial_state[a][b][c] = cell(random.random())
    aurora = cellular_auomata_3D(state_matrix=initial_state, lista_celle_attive=[], rules_list=[])  # creating the aurora cellular automata
    print(aurora) # TEST visualizzazione stato
    if not input("press enter to clear ... "): os.system("cls")
    # TEST VICINATO
    print(aurora.get_neighborhood_coords(3, 3, 3))
    print(aurora.get_neighborhood_coords(0, 0, 0))
    print(aurora.get_neighborhood_coords(-3, -3, -3))
    if not input("press enter to clear ... "): os.system("cls")
