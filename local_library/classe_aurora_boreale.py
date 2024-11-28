from classe_automa_cellulare import *

class AuroraBoreale():
    """
lambda	630	        557.70	    760	        391.40	    520	        654.80
eV	    1.97	    2.22	    1.63	    3.17	    2.38	    1.89
rgb	    (255,79,0)	(189,255,0)	(148,0,0)	(123,0,145)	(54,255,0)	(245,0,0)
part.             O1		             N2                      N1	
    """

    decay_species_energy_spectrum = {
        "O": [0,1.97,2.22],
        "N": [0,1.63,3.17],
        "N2": [0,2.38,3.17]
    }
    species_rgb_spectrum = {
        "O": [0, (255,79,0), (189,255,0)],
        "N": [0, (245,0,0), (54,255,0)],
        "N2": [0, (148,0,0), (123,0,145)]
    }
    
    def __init__(self, _3D_magnetic_field, energy_state, species_state_dict, collisions, space_geometry):
        x0 = len(collisions)//2
        y0 = len(collisions)//2
        z0 = len(collisions)//2

        lista_celle_attive = []
        for x in len(collisions):
            for y in len(collisions[x]):
                for z in len(collisions[x][y]):
                    if collisions[x][y][z].isactive():
                        lista_celle_attive.append((x,y,z))

        #self.v = CellularAutomata3D()
        self.B = _3D_magnetic_field
        self.E = CellularAutomata3D(state_matrix=energy_state,lista_celle_attive=None,rules_list=None)
        self.Oxigen = CellularAutomata3D(state_matrix=species_state_dict["O"],lista_celle_attive=None,rules_list=None)
        self.Oxigen2 = CellularAutomata3D(state_matrix=species_state_dict["O2"],lista_celle_attive=None,rules_list=None)
        self.Nitrogen = CellularAutomata3D(state_matrix=species_state_dict["N"],lista_celle_attive=None,rules_list=None)
        self.Nitrogen2 = CellularAutomata3D(state_matrix=species_state_dict["N2"],lista_celle_attive=None,rules_list=None)
        # pensare a una possibile matrice di probabilità basata sulla somma degli scattering dei vicini

        rules_list = [self.emission, self.diffusion, self.eccitation]

    def emissione():
        pass

    def diffusione():
        pass

    def eccitazione():
        pass

if __name__ == "__main__":
    a = 6378137 # diametro lungo superficie terrestre [metri]
    b = 6357752 # diametro corto superficie terrestre [metri]
    termosfera = lambda x,y,z: (1+85000/a)**2 <= (x/a)**2+(y/a)**2+(z/b)**2 >= (1+600000/a)**2 # (i raggi sono espressi in metri)
    atmosfera = lambda x,y,z: 1 <= (x/a)**2+(y/a)**2+(z/b)**2 >= (1+600000/a)**2 # fino alla fine della termosfera (l'esosfera ha probabilità di interazione troppo bassa)

    # un automa per ogni parametro variabile delle celle, una matrice numpy
    # per ogni parametro non variabile al progredire della simulazione