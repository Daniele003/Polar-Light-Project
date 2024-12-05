from classe_automa_cellulare import *
from scipy import constants as const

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
    
    def __init__(self, atmosphere_state_dict, decay_emission_spectrum, space_geometry, cell_kilometers, messages=False):
        self.echo = messages
        dim = len(atmosphere_state_dict[0][0])

        x0 = dim//2
        y0 = dim//2
        z0 = dim//2
        self.geometry = lambda x,y,z: space_geometry(x-x0, y-y0, z-z0)
        self.l = cell_kilometers

        celle_attive = [] # celle che possono emettere fotoni, ovvero con stati eccitati
        for species in atmosphere_state_dict.keys():
            for n in range(len(atmosphere_state_dict[species])):
                if n > 0:
                    for x in len(atmosphere_state_dict[species,n]):
                        for y in len(atmosphere_state_dict[species,n,x]):
                            for z in len(atmosphere_state_dict[species,x,y]):
                                if atmosphere_state_dict[species,x,y,z] > 0:
                                    celle_attive.append((x,y,z))
        
        # modello atmosferico ()
        self.atmosphere = [
            [
                CellularAutomata3D(
                    state_matrix=np.array(n_state),
                    lista_celle_attive=celle_attive.copy(),
                    rules_list=[excitation, decay_probability],
                    simulation_space_geometry=self.geometry,
                    avvisi=messages
                )
                for n_state in species
            ]
            for species in atmosphere_state_dict.keys()
        ]

        # modello di diffusione della luce
        self.photons = {
            energy: CellularAutomata3D(
                state_matrix=np.zeros(shape=(dim, dim, dim)),
                lista_celle_attive=celle_attive.copy(),
                rules_list=[Rayleigh, Lambert_Beer],
                simulation_space_geometry=self.geometry,
                avvisi=messages
            )
            for energy in decay_emission_spectrum.values()
        }

        # creare le regole e prendere una funzione che passa dall'energia al colore (potrei riutilizzare quella nel codice di interazione utilizzando λ = c/ν = c h / E)
            
        '''self.B = _3D_magnetic_field
        self.collisions = collisions_hypercube

        self.v = CellularAutomata3D()

        rules_list = [self.emission, self.diffusion, self.eccitation]'''

    def emissione():
        pass

    def diffusione():
        pass

    def eccitazione():
        pass

    def play(self, steps=1):
        for _ in range(steps):
            # fai evolvere tutti gli automi cellulari
            if self.echo:
                print(f"play({steps}) execution ... {100*_/steps}%")
    
    def getViewCube():
        pass

def add_frame(aurora, video_title=""):
    pass

def λ(E): return const.h*const.c/E

def color_deg(λ):
    # spettro visibile: 780[nm] → 380[nm]
    # spettro hsl equivalente: 0 → 280
    c = 280/(780-380)
    return c*(780-λ*1e9)

if __name__ == "__main__":
    a = 6378137 # diametro lungo superficie terrestre [metri]
    b = 6357752 # diametro corto superficie terrestre [metri]
    termosfera = lambda x,y,z: (1+85000/a)**2 <= (x/a)**2+(y/a)**2+(z/b)**2 >= (1+600000/a)**2 # (i raggi sono espressi in metri)
    atmosfera = lambda x,y,z: 1 <= (x/a)**2+(y/a)**2+(z/b)**2 >= (1+600000/a)**2 # fino alla fine della termosfera (l'esosfera ha probabilità di interazione troppo bassa)

    # un automa per ogni parametro variabile delle celle, una matrice numpy
    # per ogni parametro non variabile al progredire della simulazione