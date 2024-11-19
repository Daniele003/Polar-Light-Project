import os
import numpy as np
import random
from local_library.classe_automa_cellulare import cell, cellular_auomata_3D

active_cells = []

# Definizione delle celle attive iniziali
def create_initial_state(dimensione):
    state_matrix = np.empty((dimensione, dimensione, dimensione), dtype=object)
    for i in range(dimensione):
        for j in range(dimensione):
            for k in range(dimensione):
                state_matrix[i, j, k] = cell(random.randint(0, 1))
                if state_matrix[i,j,k].is_active(): active_cells.append((i,j,k))
    return state_matrix

# Definizione di due regole semplici
def rule_1(cella, vicinato):
    active_neighbors = sum(1 for neighbor in vicinato.values() if neighbor is not None and isinstance(neighbor, cell) and neighbor.item().is_active())
    if cella.is_active():
        if active_neighbors < 2 or active_neighbors > 3:
            return cell(0)  # La cella muore per sotto- o sovraffollamento
    else:
        if active_neighbors == 3:
            return cell(1)  # La cella nasce
    return cella  # Altrimenti la cella rimane com'è

rule_2 = lambda c,n: cell(1*(not np.sum([a for a in n.values()]) == 0))
rule_3 = lambda c,v: cell(int(bool(str(np.array((0,-1,0))) in v.keys())))

# Creazione della matrice di stato iniziale
dimensione = 3
state_matrix = create_initial_state(dimensione)

# Definizione della lista delle celle attive iniziali (per esempio, tutte)
#active_cells = [(x, y, z) for x in range(dimensione) for y in range(dimensione) for z in range(dimensione)]

# Creazione dell'automa cellulare 3D
rules_list = [rule_3]
automata = cellular_auomata_3D(state_matrix, active_cells, rules_list)

# Visualizzazione dello stato iniziale
print("Stato iniziale:")
print(automata)

# Esecuzione di alcune iterazioni
for t in range(10):  # Eseguiamo 10 iterazioni
    s1 = np.vectorize(str)(automata.next_state(save=False, reduced=False))
    s2 = np.vectorize(str)(automata.next_state(save=False, reduced=True))
    print("le due simulazioni si equivalgono: ", str(s1) == str(s2))
    print(f"\nStato dopo iterazione {t + 1}:")
    print("s1:\n",str(s1),"\ns2:\n",str(s2))
    if not input("press enter to clear ... "): os.system("cls")
