import numpy as np


class cellular_auomata_3D:
    def __init__(self, state_matrix, lista_celle_attive, rules_list, simulation_space_geometry = lambda x,y,z: x**2+y**2+z**2 <= 10**2):
        self.state = state_matrix
        self.active_cells = lista_celle_attive
        self.rules = rules_list
        self.domain = simulation_space_geometry       # use this lamba function to check if you should simulate the cell or not. (the default geometry is a sphere with radius 10).
    
    def get_neighborhood(self,x,y,z):
        neighbours = []
        pos = np.array([x,y,z])
        changes = np.array([
            [-1,-1,-1],
            [-1,-1,0],
            [-1,-1,1],
            [-1,0,-1],
            [-1,0,0],
            [-1,0,1],
            [-1,1,-1],
            [-1,1,0],
            [-1,1,1],
            [0,-1,-1],
            [0,-1,0],
            [0,-1,1],
            [0,0,-1],
            [0,0,0],
            [0,0,1],
            [0,1,-1],
            [0,1,0],
            [0,1,1],
            [1,-1,-1],
            [1,-1,0],
            [1,-1,1],
            [1,0,-1],
            [1,0,0],
            [1,0,1],
            [1,1,-1],
            [1,1,0],
            [1,1,1]
        ])
        for v in changes:
            target = pos + v
            if self.domain(target[0],target[1],target[2]):
                if np.all(target >= 0) and np.all(target < self.state.shape): # controllo che la cella sia presente nella matrice e non sia fuori
                    neighbours.append(target)
                else:
                    print("WARNING: the domain admit ("+str(target)+") out of bound for the state matrix!")
        return neighbours

    def apply_rules(self,x,y,z):
        # defining the neighborhood
        return

    def next_state(self,save=True):
        # si potrebbe gestire tramite una lista contenente le celle attive, ma per questo caso specifico il numero delle celle da simulare aumenta molto rapidamente quindi potrbbe essere più efficiente gestirlo direttamente copiando la matrice numpy
        new_state = self.state.copy()
        for x,y,z in self.active_cells:
            new_state[x][y][z] = apply_rules(x,y,z)
        if save:
            self.state = new_state
        return new_state
        

if __name__ == "__main__":
    #initializing space
    space_dim = (10,10,10)
    initial_state = np.random.rand(space_dim) # esempio randomico
    # creating the aurora cellular automata
    aurora = cellular_auomata_3D(initial_state,[])

