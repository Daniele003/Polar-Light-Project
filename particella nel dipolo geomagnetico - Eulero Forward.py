import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D

# Impostazioni della simulazione
num_particles = 100  # Numero di particelle
num_steps = 200  # Numero di passi della simulazione
dt = 0.05  # Passo temporale

# Parametri del campo magnetico terrestre (approssimato come dipolo)
earth_radius = 6371e3  # Raggio della Terra in metri
karman_line = 100e3  # Altitudine della linea di Kármán in metri
dipole_moment = 7.9e22  # Momento di dipolo magnetico terrestre in A·m^2

# Generazione delle particelle iniziali
# Forzo le posizioni iniziali di tutte le particelle all'interno dell'atmosfera "vicino" al polo nord
theta = np.random.uniform(0, 2 * np.pi, num_particles)
phi = np.random.uniform(0, np.pi/2, num_particles) # parte da zero perchè la parte speculare è già inclusa da theta
r = earth_radius + np.random.uniform(0, karman_line, num_particles)  
x = r * np.cos(theta) * np.sin(phi)
y = r * np.sin(theta) * np.sin(phi)
z = r * np.cos(phi)

# Velocità iniziali casuali (in generale, per qualsiasi velocità le particelle tenderanno ad allontanarsi, il vettore velocità determina che curva seguirà nello specifico)
vx = 1e4 * np.random.uniform(-0.1, 0.1, num_particles)
vy = 1e4 * np.random.uniform(-0.1, 0.1, num_particles)
vz = 1e3 * np.random.uniform(0, 0.1, num_particles)

# Liste per memorizzare le posizioni delle particelle
positions = np.zeros((num_particles, num_steps, 3))

# Creazione della figura per l'animazione
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# Funzione per impostare le proporzioni degli assi uguali
def set_axes_equal(ax):
    """Imposta le proporzioni degli assi uguali per una visualizzazione 3D."""
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = abs(x_limits[1] - x_limits[0])
    y_range = abs(y_limits[1] - y_limits[0])
    z_range = abs(z_limits[1] - z_limits[0])

    range_max = max([x_range, y_range, z_range])
    mid_x = np.mean(x_limits)
    mid_y = np.mean(y_limits)
    mid_z = np.mean(z_limits)

    ax.set_xlim3d([mid_x - range_max/2, mid_x + range_max/2])
    ax.set_ylim3d([mid_y - range_max/2, mid_y + range_max/2])
    ax.set_zlim3d([mid_z - range_max/2, mid_z + range_max/2])

# Funzione per aggiornare la visualizzazione delle particelle e delle traiettorie
def update(frame):
    global x, y, z, vx, vy, vz
    
    # Aggiornamento delle posizioni
    x += vx * dt
    y += vy * dt
    z += vz * dt

    # Aggiornamento delle velocità (effetto del campo magnetico)
    vx += -y * dt * 0.1
    vy += x * dt * 0.1
    vz += -z * dt * 0.1

    # Aggiornamento delle posizioni nel tempo
    positions[:, frame] = np.stack([x, y, z], axis=1)

    # Cancella gli scatter plot e le linee precedenti
    ax.clear()
    
    # Aggiungere vettori del campo magnetico
    sc = ax.scatter(x, y, z, c=z, cmap='viridis', marker='o', label='Particelle')

    # Aggiunta della superficie terrestre
    u = np.linspace(0, 2 * np.pi, 100)
    v = np.linspace(0, np.pi, 100)
    x_sphere = earth_radius * np.outer(np.cos(u), np.sin(v))
    y_sphere = earth_radius * np.outer(np.sin(u), np.sin(v))
    z_sphere = earth_radius * np.outer(np.ones(np.size(u)), np.cos(v))
    #ax.plot_surface(x_sphere, y_sphere, z_sphere, cmap='terrain', alpha=0.3, label='Terra')

    # Aggiunta della superficie della linea di Kármán
    x_atm = (earth_radius + karman_line) * np.outer(np.cos(u), np.sin(v))
    y_atm = (earth_radius + karman_line) * np.outer(np.sin(u), np.sin(v))
    z_atm = (earth_radius + karman_line) * np.outer(np.ones(np.size(u)), np.cos(v))
    ax.plot_surface(x_atm, y_atm, z_atm, cmap='Blues', alpha=0.3, label='Linea di Kármán')

    # Aggiungere le traiettorie delle particelle
    for i in range(num_particles):
        ax.plot3D(positions[i, :frame+1, 0], positions[i, :frame+1, 1], positions[i, :frame+1, 2], color="green", alpha=0.2, linewidth=2)

    set_axes_equal(ax)  # Imposta le proporzioni degli assi uguali
    ax.legend()  # Aggiungi la legenda
    return sc,

# Creazione dell'animazione
ani = FuncAnimation(fig, update, frames=num_steps, interval=50, blit=False)

ax.set_title('Simulazione di un\'Aurora Boreale')
plt.show()
