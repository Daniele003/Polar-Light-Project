import json
import numpy as np
import plotly.graph_objects as go
from PIL import Image
import scipy.constants as Cs
from scipy.constants import mu_0 as μ0, pi as π

# --- 1. IMPOSTAZIONI DELLA SIMULAZIONE ---
num_particles = 10
num_steps = 2000
dt = 2e-10
frame_stride = 20  # 100 frame totali per un'animazione fluida e leggera

earth_radius = 6371e3
karman_line = 100e3
final_frontier = 600e3
dipole_moment = np.array([0.0, 0.0, 7.9e22])

q = Cs.elementary_charge
m = Cs.proton_mass
q_m_ratio = q / m
B_PREFACTOR = μ0 / (4.0 * π)


def magnetic_field(r: np.ndarray) -> np.ndarray:
  r_norm_sq = np.sum(r * r, axis=1, keepdims=True)
  r_norm_5 = r_norm_sq**2.5
  dot_prod = r @ dipole_moment
  term1 = (3.0 * dot_prod[:, None] * r) / r_norm_5
  term2 = dipole_moment / r_norm_sq
  return B_PREFACTOR * (term1 - term2)


def lorentz_accel(r: np.ndarray, v: np.ndarray) -> np.ndarray:
  B = magnetic_field(r)
  return q_m_ratio * np.cross(v, B)


def step_rk4_coupled(r: np.ndarray, v: np.ndarray, dt: float):
  k1_r = v
  k1_v = lorentz_accel(r, v)

  r2 = r + 0.5 * dt * k1_r
  v2 = v + 0.5 * dt * k1_v
  k2_r = v2
  k2_v = lorentz_accel(r2, v2)

  r3 = r + 0.5 * dt * k2_r
  v3 = v + 0.5 * dt * k2_v
  k3_r = v3
  k3_v = lorentz_accel(r3, v3)

  r4 = r + dt * k3_r
  v4 = v + dt * k3_v
  k4_r = v4
  k4_v = lorentz_accel(r4, v4)

  r_next = r + (dt / 6.0) * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
  v_next = v + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
  return r_next, v_next


# --- 2. CONDIZIONI INIZIALI E SIMULAZIONE ---
rng = np.random.default_rng(42)
theta = rng.uniform(0.0, 2.0 * π, num_particles)
phi = rng.uniform(π / 12.0, π / 4.0, num_particles)
radii = (
    earth_radius
    + rng.uniform(0.0, karman_line, num_particles)
    + rng.uniform(0.0, final_frontier, num_particles)
)

r = np.column_stack([
    radii * np.cos(theta) * np.sin(phi),
    radii * np.sin(theta) * np.sin(phi),
    radii * np.cos(phi),
])
v = np.column_stack([
    1e3 * rng.uniform(-0.1, 0.1, num_particles),
    1e3 * rng.uniform(-0.1, 0.1, num_particles),
    1e2 * rng.uniform(0.0, 0.1, num_particles),
])

all_positions = np.empty((num_steps, num_particles, 3), dtype=np.float64)
all_positions[0] = r

for t in range(1, num_steps):
  r, v = step_rk4_coupled(r, v, dt)
  all_positions[t] = r


# --- 3. SFERE E TRAIETTORIE SINGOLE ---
def sphere_mesh(radius: float, n_theta: int = 60, n_phi: int = 40):
  th = np.linspace(0.0, 2.0 * π, n_theta)
  ph = np.linspace(0.0, π, n_phi)
  x0 = radius * np.outer(np.cos(th), np.sin(ph))
  y0 = radius * np.outer(np.sin(th), np.sin(ph))
  z0 = radius * np.outer(np.ones(n_theta), np.cos(ph))
  return x0, y0, z0


colorscale = [
    [0.0, "rgb(30, 59, 117)"],
    [0.2, "rgb(74, 96, 28)"],
    [0.5, "rgb(122, 126, 75)"],
    [0.8, "rgb(223, 197, 170)"],
    [1.0, "rgb(255, 255, 255)"],
]

# Indici dei trace:
# 0: Earth
# 1: Kármán line
# 2: Final frontier
# 3 .. 3+num_particles-1: singole traiettorie P0..P(N-1)
try:
  texture = np.asarray(Image.open("earth.jpg")).T
  ex, ey, ez = sphere_mesh(earth_radius, texture.shape[0], texture.shape[1])
  earth_trace = go.Surface(
      x=ex,
      y=ey,
      z=ez,
      surfacecolor=texture,
      colorscale=colorscale,
      name="Earth",
      legendgroup="spheres",
      showscale=False,
      opacity=0.95,
      visible=True,
  )
except FileNotFoundError:
  ex, ey, ez = sphere_mesh(earth_radius)
  earth_trace = go.Surface(
      x=ex,
      y=ey,
      z=ez,
      colorscale="Blues",
      name="Earth",
      legendgroup="spheres",
      showscale=False,
      opacity=0.9,
      visible=True,
  )

ax, ay, az = sphere_mesh(earth_radius + karman_line)
atm_trace = go.Surface(
    x=ax,
    y=ay,
    z=az,
    colorscale="Blues",
    name="Kármán line",
    legendgroup="spheres",
    showscale=False,
    opacity=0.22,
    visible=True,
)

hx, hy, hz = sphere_mesh(earth_radius + karman_line + final_frontier)
high_atm_trace = go.Surface(
    x=hx,
    y=hy,
    z=hz,
    colorscale="Viridis",
    name="Final frontier",
    legendgroup="spheres",
    showscale=False,
    opacity=0.16,
    visible=True,
)

fig = go.Figure(data=[earth_trace, atm_trace, high_atm_trace])

# Stato iniziale (passo 0) per ogni particella
for i in range(num_particles):
  fig.add_trace(
      go.Scatter3d(
          x=[all_positions[0, i, 0]],
          y=[all_positions[0, i, 1]],
          z=[all_positions[0, i, 2]],
          mode="lines+markers",
          marker=dict(size=4),
          line=dict(width=2.5),
          name=f"P{i} (START→END)",
          legendgroup="particles",
          visible=True,
      )
  )

total_traces = 3 + num_particles
particle_indices = list(range(3, total_traces))

# --- 4. FRAME PER LO SLIDER TEMPORALE ---
step_indices = list(range(0, num_steps, frame_stride))
if step_indices[-1] != num_steps - 1:
  step_indices.append(num_steps - 1)

frames = []
slider_steps = []

for idx, k in enumerate(step_indices):
  frame_name = f"step_{k}"
  frame_data = []
  for i in range(num_particles):
    px = all_positions[: k + 1, i, 0]
    py = all_positions[: k + 1, i, 1]
    pz = all_positions[: k + 1, i, 2]

    # Evidenzia il punto iniziale (size=4) e la posizione corrente all'istante k (size=5)
    if k == 0:
      marker_sizes = [4]
    elif k == 1:
      marker_sizes = [4, 5]
    else:
      marker_sizes = [4] + [1.5] * (k - 1) + [5]

    frame_data.append(
        go.Scatter3d(
            x=px,
            y=py,
            z=pz,
            marker=dict(size=marker_sizes),
        )
    )

  frames.append(
      go.Frame(
          name=frame_name,
          data=frame_data,
          traces=particle_indices,
      )
  )

  t_elapsed = k * dt
  slider_steps.append(
      dict(
          method="animate",
          args=[
              [frame_name],
              dict(
                  mode="immediate",
                  frame=dict(duration=0, redraw=True),
                  transition=dict(duration=0),
              ),
          ],
          label=f"{t_elapsed:.1e}s",
      )
  )

fig.frames = frames

# --- 5. CONTROLLI SFERE, TRAIETTORIE E ANIMAZIONE ---
sphere_menu_buttons = []
sphere_names = ["Earth", "Kármán line", "Final frontier"]
for s_idx, s_name in enumerate(sphere_names):
  sphere_menu_buttons.append(
      dict(
          label=f"Nascondi {s_name}",
          method="restyle",
          args=[{"visible": False}, [s_idx]],
      )
  )
  sphere_menu_buttons.append(
      dict(
          label=f"Mostra {s_name}",
          method="restyle",
          args=[{"visible": True}, [s_idx]],
      )
  )

particle_menu_buttons = [
    dict(
        label="Tutte le traiettorie",
        method="restyle",
        args=[{"visible": True}, particle_indices],
    )
]
for i in range(num_particles):
  vis_per_particle = [False] * num_particles
  vis_per_particle[i] = True
  particle_menu_buttons.append(
      dict(
          label=f"Solo P{i}",
          method="restyle",
          args=[{"visible": vis_per_particle}, particle_indices],
      )
  )

play_pause_buttons = [
    dict(
        label="Play",
        method="animate",
        args=[
            None,
            dict(
                frame=dict(duration=50, redraw=True),
                transition=dict(duration=0),
                fromcurrent=True,
                mode="immediate",
            ),
        ],
    ),
    dict(
        label="Pausa",
        method="animate",
        args=[
            [None],
            dict(
                frame=dict(duration=0, redraw=False),
                transition=dict(duration=0),
                mode="immediate",
            ),
        ],
    ),
]

axis_range = [-0.3e8, 0.3e8]
camera_pose = dict(
    eye=dict(x=1.6, y=1.6, z=1.1),
    up=dict(x=0.0, y=0.0, z=1.0),
    center=dict(x=0.0, y=0.0, z=0.0),
)

fig.update_layout(
    margin=dict(t=115, l=10, r=10, b=95),
    scene=dict(
        xaxis=dict(range=axis_range, title=dict(text="X [m]")),
        yaxis=dict(range=axis_range, title=dict(text="Y [m]")),
        zaxis=dict(range=axis_range, title=dict(text="Z [m]")),
        aspectmode="cube",
        camera=camera_pose,
    ),
    legend=dict(
        groupclick="toggleitem",
        title=dict(text="Singole voci (clic per attivare/disattivare)"),
    ),
    updatemenus=[
        dict(
            buttons=sphere_menu_buttons,
            direction="down",
            x=0.0,
            y=1.15,
            xanchor="left",
            yanchor="top",
            showactive=False,
        ),
        dict(
            buttons=particle_menu_buttons,
            direction="down",
            x=0.35,
            y=1.15,
            xanchor="left",
            yanchor="top",
            showactive=False,
        ),
        dict(
            buttons=play_pause_buttons,
            type="buttons",
            direction="left",
            x=0.0,
            y=0.02,
            xanchor="left",
            yanchor="bottom",
            showactive=False,
        ),
    ],
    sliders=[
        dict(
            active=0,
            currentvalue=dict(
                prefix="Tempo trascorso: ",
                visible=True,
                xanchor="right",
            ),
            pad=dict(t=45, b=10),
            len=0.82,
            x=0.16,
            y=0.0,
            steps=slider_steps,
        )
    ],
    title=dict(
        text=f"Simulazione {dt * num_steps:.2e} s — Slider temporale e controllo 3D"
    ),
)

with open("screenshot_camera_meta.json", "w", encoding="utf-8") as f:
  json.dump(
      {
          "camera": camera_pose,
          "axis_range": axis_range,
          "dt": dt,
          "num_steps": num_steps,
          "frame_stride": frame_stride,
      },
      f,
      indent=2,
  )

fig.show()