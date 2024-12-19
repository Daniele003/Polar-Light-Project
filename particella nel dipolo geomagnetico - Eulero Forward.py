
import numpy as np
import scipy.constants as Cs
from scipy.constants import pi as π, mu_0 as μ0
import plotly.graph_objects as go
from skimage import io
from PIL import Image

# Impostazioni della simulazione
num_particles = int(1e2)  # Numero di particelle
num_steps = int(1e3)  # Numero di passi della simulazione
dt = 2e-11  # Passo temporale

# Costanti e parametri
τ = 2e-2  # intervallo di tempo in cui la luce è visibile (in secondi)
earth_radius = 6371e3  # Raggio della Terra in metri
karman_line = 100e3  # Altitudine della linea di Kármán in metri
final_frontier = 600e3  # Altitudine della linea di Kármán in metri
dipole_moment = np.array(
    [0, 0, 7.9e22]
)  # Momento di dipolo magnetico terrestre (A·m^2)

# Proprietà delle particelle (protoni)
q = Cs.elementary_charge
m = Cs.proton_mass
q_m_ratio = q / m  # Rapporto carica/massa (costante)


# Funzione per il campo magnetico terrestre (vettorializzato)
def magnetic_field(r):
    r_norm_sq = np.sum(r**2, axis=1, keepdims=True)
    r_norm_5 = r_norm_sq ** (5 / 2)
    dot_product = np.dot(r, dipole_moment)
    term1 = (3 * dot_product[:, None] * r) / r_norm_5
    term2 = dipole_moment / r_norm_sq
    B = (μ0 / (4 * π)) * (term1 - term2)
    return B


print("Generazione delle condizioni iniziali ...")
# coordinate polari
theta = np.random.uniform(0, 2 * π, num_particles)
phi = np.random.uniform(π / 12, π / 4, num_particles)
radii = (
    earth_radius
    + np.random.uniform(0, karman_line, num_particles)
    + np.random.uniform(0, final_frontier, num_particles)
)
# Posizioni iniziali
x = radii * np.cos(theta) * np.sin(phi)
y = radii * np.sin(theta) * np.sin(phi)
z = radii * np.cos(phi)
r = np.stack(
    [x, y, z], axis=1
)  # facciamo in modo che le righe siano gli assi e le colonne le particelle

# Velocità iniziali
vx = 1e4 * np.random.uniform(-0.1, 0.1, num_particles)
vy = 1e4 * np.random.uniform(-0.1, 0.1, num_particles)
vz = 1e3 * np.random.uniform(0, 0.1, num_particles)
v = np.stack(
    [vx, vy, vz], axis=1
)  # facciamo in modo che le righe siano gli assi e le colonne le particelle
print("♪ Fatto\n")

# Lista per memorizzare le posizioni nel tempo
all_positions = np.zeros(shape=(num_steps, num_particles, 3))
all_positions[0] = r

print(f"le condizioni iniziali sono:\n velocità:\n{v}\n posizioni:\n{r}\n")

# Simulazione
print("comincio i calcoli della simulazione ...")
print(
    "                                                                                                   ↓ fine"
)
progress = 0
for t in range(1, num_steps):
    # forza di lorentz: m*(d²x/dt²) = q*(E + v×B)
    # forza di lorentz: m*(dv/dt) = q*(v×B)
    # assumiamo E=0
    B = magnetic_field(r=r)
    v_cross_B = np.cross(v, B)
    v += q_m_ratio * v_cross_B * dt
    r += v * dt
    all_positions[t] = r

    if int(100 * t / num_steps) > progress:
        print("▮", end="")
        progress += 1
print("\n♪ Fatto\n")


# GRAFICA
print("AVVIO DEL CARICAMENTO DEI GRAFICI")
planet_name = "earth"
colorscale = [
    [0.0, "rgb(30, 59, 117)"],
    [0.1, "rgb(46, 68, 21)"],
    [0.2, "rgb(74, 96, 28)"],
    [0.3, "rgb(115,141,90)"],
    [0.4, "rgb(122, 126, 75)"],
    [0.6, "rgb(122, 126, 75)"],
    [0.7, "rgb(141,115,96)"],
    [0.8, "rgb(223, 197, 170)"],
    [0.9, "rgb(237,214,183)"],
    [1.0, "rgb(255, 255, 255)"],
]


def sphere(size, texture):
    N_lat = int(texture.shape[0])
    N_lon = int(texture.shape[1])
    theta = np.linspace(0, 2 * π, N_lat)
    phi = np.linspace(0, π, N_lon)

    # Set up coordinates for points on the sphere
    x0 = size * np.outer(np.cos(theta), np.sin(phi))
    y0 = size * np.outer(np.sin(theta), np.sin(phi))
    z0 = size * np.outer(np.ones(N_lat), np.cos(phi))

    # Set up trace
    return x0, y0, z0


print("Creazione del pianeta e la sua atmosfera ...")
# earth
texture = np.asarray(Image.open("earth.jpg".format(planet_name))).T

x, y, z = sphere(earth_radius, texture)
earth = go.Surface(
    x=x,
    y=y,
    z=z,
    surfacecolor=texture,
    colorscale=colorscale,
    name=planet_name,
    showscale=False,
    showlegend=True,
)

# atmosphere
x, y, z = sphere((earth_radius + karman_line), np.zeros(shape=(100, 100)))
atm = go.Surface(
    x=x,
    y=y,
    z=z,
    colorscale="blues",
    name="karman line",
    showscale=False,
    showlegend=True,
    opacity=0.3,
)

# atmosphere
x, y, z = sphere(
    (earth_radius + karman_line + final_frontier), np.zeros(shape=(100, 100))
)
high_atm = go.Surface(
    x=x,
    y=y,
    z=z,
    colorscale="deep",
    name="final frontier",
    showscale=False,
    showlegend=True,
    opacity=0.3,
)
print("♪ Fatto\n")

print("PRIMO GRAFICO:")
fig1 = go.Figure()
fig1.add_trace(earth)
fig1.add_trace(atm)
fig1.add_trace(high_atm)

# particles
print("comincio a disegnare le traiettorie ...")
print(
    "                                                                                                   ↓ fine"
)
progress = 0
for i in range(num_particles):
    fig1.add_trace(
        go.Scatter3d(
            x=all_positions[:, i, 0],
            y=all_positions[:, i, 1],
            z=all_positions[:, i, 2],
            name=f"particle{i}",
            mode="lines",
            line=dict(color="black", width=1),
        )
    )
    if int(100 * i / num_particles) > progress:
        print("▮" * int(100 / num_particles), end="")
        progress += 1
print("\n♪ Fatto\n")


# layout
fig1.update_layout(
    scene=dict(
        xaxis=dict(range=[-0.3e8, 0.3e8]),
        yaxis=dict(range=[-0.3e8, 0.3e8]),
        zaxis=dict(range=[-0.3e8, 0.3e8]),
        aspectratio=dict(x=1, y=1, z=1),
    ),
    title=f"{int(dt*num_steps*1000)/1000}[s] di Aurora Boreale (Traiettorie)",
)

fig1.show()

print("SECONDO GRAFICO:")
# parametri
light_step_length = int(τ / dt)  # num_steps si semplifica sopra e sotto
if light_step_length > num_steps:
    light_step_length = num_steps

'''
#!!NON FUNZIONA ANCORA!!
# Creazione dei frame
frames = []
for t in range(0, num_steps, light_step_length):
    begin = t
    stop = min(t + light_step_length, num_steps)  # non oltrepassare num_steps
    frames.append(
        go.Frame(
            name=f"frame{t+1}",
            data=[
                go.Scatter3d(
                    x=all_positions[begin:stop, i, 0],
                    y=all_positions[begin:stop, i, 1],
                    z=all_positions[begin:stop, i, 2],
                    name=f"particle{i}",
                    mode="markers+lines",  # Usa markers+lines per animare la traiettoria
                    line=dict(color="green", width=2),
                    marker=dict(color="green", size=4),  # Rendi visibili i punti
                )
                for i in range(num_particles)
            ]
        )
    )

# Layout dell'animazione 3D con controlli di play/pause
layout = go.Layout(
    title="Animazione della dinamica delle particelle",
    scene=dict(
        xaxis=dict(range=[-1e7, 1e7]),
        yaxis=dict(range=[-1e7, 1e7]),
        zaxis=dict(range=[-1e7, 1e7]),
        aspectratio=dict(x=1, y=1, z=1)
    ),
    updatemenus=[{
        "buttons": [
            {
                "args": [None, {"frame": {"duration": 1000, "redraw": True}, "fromcurrent": False, "loop": True}],
                "label": "Play",
                "method": "animate"
            },
            {
                "args": [None, {"frame": {"duration": 1000, "redraw": False}, "fromcurrent": False, "loop": True}],
                "label": "Restart",
                "method": "animate"
            },
            {
                "args": [None, {"frame": {"duration": 0, "redraw": False}, "mode": "immediate", "fromcurrent": False}],
                "label": "Pause",
                "method": "animate"
            }
        ],
        "direction": "left",
        "pad": {"r": 10, "t": 87},
        "showactive": False,
        "type": "buttons",
        "x": 0.1,
        "xanchor": "right",
        "y": 0,
        "yanchor": "top"
    }]
)

# Creazione della figura con i frames
fig2 = go.Figure(
    data=[go.Scatter3d(
            x=all_positions[0, :, 0],
            y=all_positions[0, :, 1],
            z=all_positions[0, :, 2],
            name="particles",
            mode="markers",
            marker=dict(color="green", size=3),
        ), earth, atm, high_atm
    ],
    layout=layout,
    frames=frames,
)

fig2.show()
'''