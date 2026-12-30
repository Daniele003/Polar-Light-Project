"""Protoni intrappolati nel campo di dipolo terrestre (particelle non interagenti).

Forza di Lorentz relativistica, integratore di Boris (o RK4 per confronto),
condizioni iniziali in (L, energia, pitch angle) e confronto con la teoria.
"""
import json

import numpy as np
import plotly.graph_objects as go
from PIL import Image
from plotly.subplots import make_subplots
from scipy import constants as C
from scipy.optimize import brentq

# --- 1. IMPOSTAZIONI ---
RE = 6371e3                  # raggio terrestre [m]
H_LOSS = 100e3               # sotto questa quota la particella è persa [m]
M_DIP = -7.8e22              # momento di dipolo lungo z [A m^2], punta a sud
Q, M0 = C.e, C.m_p
K = C.mu_0 / (4 * np.pi) * M_DIP
B_E = abs(K) / RE**3         # campo equatoriale al suolo [T]

INTEGRATOR = "boris"         # "boris" oppure "rk4"
T_SIM = 60.0                 # durata [s]
STEPS_PER_GYRO = 25          # passi per giro nel punto di campo più intenso
N_SAVE = 30000               # campioni salvati

# L, energia cinetica [MeV], pitch angle equatoriale [gradi], longitudine [gradi]
PARTICLES = [
    (2.0, 10, 90, 0),
    (2.0, 10, 60, 72),
    (2.0, 10, 35, 144),
    (2.5, 20, 45, 216),
    (2.0, 10, 10, 288),      # dentro il cono di perdita
]


# --- 2. FISICA ---
def B_field(r):
    """Dipolo: B = mu0/4pi [3 (m.r) r / r^5 - m / r^3], con m = M_DIP z."""
    r2 = np.einsum("ij,ij->i", r, r)
    B = (3 * K * r[:, 2] / r2**2.5)[:, None] * r
    B[:, 2] -= K / r2**1.5
    return B


def cross(a, b):             # molto più veloce di np.cross per array piccoli
    ax, ay, az = a.T
    bx, by, bz = b.T
    return np.array([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx]).T


def initial_state(particles):
    """Centro di guida sull'equatore a distanza L*RE. u = gamma*v."""
    L, E, alpha, lon = np.array(particles, dtype=float).T
    alpha, lon = np.radians(alpha), np.radians(lon)
    gamma = 1 + E * 1e6 * C.e / (M0 * C.c**2)
    speed = C.c * np.sqrt(1 - 1 / gamma**2)

    radial = np.column_stack([np.cos(lon), np.sin(lon), np.zeros_like(lon)])
    gc = L[:, None] * RE * radial
    B = B_field(gc)
    Bn = np.linalg.norm(B, axis=1, keepdims=True)
    b = B / Bn
    v = speed[:, None] * (np.sin(alpha)[:, None] * radial + np.cos(alpha)[:, None] * b)
    # sposta la particella di un raggio di girazione rispetto al centro di guida
    r = gc + cross(b, v) * (gamma[:, None] * M0 / (Q * Bn))
    return r, gamma[:, None] * v, gamma, speed, L, alpha


def step_boris(r, u, gamma, dt):
    """Drift-rotazione-drift: conserva esattamente l'energia in un campo magnetico."""
    v = u / gamma[:, None]
    r_half = r + 0.5 * dt * v
    t = B_field(r_half) * (Q * dt / (2 * M0 * gamma))[:, None]
    s = 2 * t / (1 + np.einsum("ij,ij->i", t, t))[:, None]
    u_new = u + cross(u + cross(u, t), s)
    return r_half + 0.5 * dt * u_new / gamma[:, None], u_new


def step_rk4(r, u, gamma, dt):
    def f(r_, u_):
        v_ = u_ / gamma[:, None]
        return v_, (Q / M0) * cross(v_, B_field(r_))

    k1r, k1u = f(r, u)
    k2r, k2u = f(r + dt / 2 * k1r, u + dt / 2 * k1u)
    k3r, k3u = f(r + dt / 2 * k2r, u + dt / 2 * k2u)
    k4r, k4u = f(r + dt * k3r, u + dt * k3u)
    return (r + dt / 6 * (k1r + 2 * k2r + 2 * k3r + k4r),
            u + dt / 6 * (k1u + 2 * k2u + 2 * k3u + k4u))


def choose_dt(gamma, L, alpha):
    """dt dal girostadio più breve: nel punto specchio o alla quota di perdita."""
    B_eq = B_E / L**3
    r_loss = 1 + H_LOSS / RE
    B_loss = B_E / r_loss**3 * np.sqrt(4 - 3 * r_loss / L)
    B_max = np.minimum(B_eq / np.sin(alpha)**2, B_loss)
    return np.min(2 * np.pi * gamma * M0 / (Q * B_max)) / STEPS_PER_GYRO


def simulate(particles):
    r, u, gamma, speed, L, alpha = initial_state(particles)
    dt = choose_dt(gamma, L, alpha)
    n_steps = int(np.ceil(T_SIM / dt))
    every = max(1, n_steps // N_SAVE)
    n_save = n_steps // every + 1
    R = np.full((n_save, len(r), 3), np.nan)
    U = np.full_like(R, np.nan)
    R[0], U[0] = r, u
    alive = np.ones(len(r), dtype=bool)
    step = step_boris if INTEGRATOR == "boris" else step_rk4
    print(f"dt = {dt:.2e} s, {n_steps} passi...")

    for n in range(1, n_steps + 1):
        r_new, u_new = step(r, u, gamma, dt)
        r = np.where(alive[:, None], r_new, r)
        u = np.where(alive[:, None], u_new, u)
        alive &= np.einsum("ij,ij->i", r, r) > (RE + H_LOSS)**2
        if n % every == 0:
            R[n // every, alive] = r[alive]
            U[n // every, alive] = u[alive]

    time = np.arange(n_save) * every * dt
    return time, R, U, gamma, speed, L, alpha, alive


# --- 3. TEORIA E DIAGNOSTICHE ---
def mirror_latitude(alpha):
    f = lambda x: np.cos(x)**6 / np.sqrt(1 + 3 * np.sin(x)**2) - np.sin(alpha)**2
    return 0.0 if f(0) <= 1e-12 else brentq(f, 0, np.pi / 2 - 1e-9)


def report(time, R, U, gamma, speed, L, alpha, alive):
    print(f"\n{'P':>2} {'stato':>7} {'errore E':>9} {'lat.spec. sim/teo':>18} "
          f"{'T rimbalzo sim/teo [s]':>23} {'T deriva sim/teo [s]':>22}")
    for i in range(R.shape[1]):
        ok = np.isfinite(R[:, i, 0])
        t, (x, y, z) = time[ok], R[ok, i].T
        u2 = np.sum(U[ok, i]**2, axis=1)
        err = np.max(np.abs(u2 / u2[0] - 1))
        if not alive[i]:
            print(f"{i:>2} {'persa':>7} {err:9.1e}   dopo t = {t[-1]:.2f} s")
            continue
        lat = np.degrees(np.max(np.abs(np.arctan2(z, np.hypot(x, y)))))
        lat_th = np.degrees(mirror_latitude(alpha[i]))

        sa = np.sin(alpha[i])
        Tb_th = 4 * L[i] * RE / speed[i] * (1.3802 - 0.3198 * (sa + np.sqrt(sa)))
        up = np.where((z[:-1] < 0) & (z[1:] >= 0))[0]
        Tb = np.mean(np.diff(t[up])) if len(up) > 1 else np.nan
        if np.max(np.abs(z)) < 0.02 * RE:      # moto equatoriale: niente rimbalzo
            Tb = Tb_th = np.nan

        Td_th = (2 * np.pi * Q * B_E * RE**2
                 / (3 * L[i] * gamma[i] * M0 * speed[i]**2 * (0.35 + 0.15 * sa)))
        Td = 2 * np.pi / abs(np.polyfit(t, np.unwrap(np.arctan2(y, x)), 1)[0])
        print(f"{i:>2} {'ok':>7} {err:9.1e} {lat:8.1f} / {lat_th:5.1f}     "
              f"{Tb:10.3f} / {Tb_th:6.3f}     {Td:9.1f} / {Td_th:6.1f}")


# --- 4. GRAFICI ---
def sphere(radius, n_lon, n_lat):
    lon = np.linspace(-np.pi, np.pi, n_lon)
    colat = np.linspace(0, np.pi, n_lat)
    return (radius * np.outer(np.cos(lon), np.sin(colat)),
            radius * np.outer(np.sin(lon), np.sin(colat)),
            radius * np.outer(np.ones(n_lon), np.cos(colat)))


def earth_surface():
    kw = dict(name="Terra", showscale=False)
    try:
        img = Image.open("earth.jpg").convert("L").resize((180, 90))
        x, y, z = sphere(1.0, 180, 90)
        return go.Surface(x=x, y=y, z=z, surfacecolor=np.asarray(img).T,
                          colorscale="Earth", **kw)
    except FileNotFoundError:
        x, y, z = sphere(1.0, 60, 40)
        return go.Surface(x=x, y=y, z=z, colorscale="Blues", **kw)


def figure_3d(time, R, n_frames=200, max_points=6000):
    pos = R / RE
    n = pos.shape[1]
    colors = ["#e45756", "#f58518", "#54a24b", "#b279a2", "#4c78a8"]
    fig = go.Figure(earth_surface())
    dec = max(1, len(time) // max_points)
    for i in range(n):          # traiettorie complete, statiche
        x, y, z = pos[::dec, i].T
        fig.add_scatter3d(x=x, y=y, z=z, mode="lines", opacity=0.5,
                          line=dict(width=2, color=colors[i % 5]),
                          name=f"P{i}", legendgroup=f"P{i}")

    def heads(k):               # solo la posizione corrente viene animata
        out = []
        for i in range(n):
            last = np.where(np.isfinite(pos[:k + 1, i, 0]))[0][-1]
            x, y, z = pos[last, i]
            out.append(go.Scatter3d(x=[x], y=[y], z=[z], mode="markers",
                                    marker=dict(size=6, color=colors[i % 5]),
                                    legendgroup=f"P{i}", showlegend=False))
        return out

    fig.add_traces(heads(0))
    idx = list(range(1 + n, 1 + 2 * n))
    ks = np.linspace(0, len(time) - 1, n_frames).astype(int)
    fig.frames = [go.Frame(name=str(k), data=heads(k), traces=idx) for k in ks]
    still = dict(mode="immediate", frame=dict(duration=0, redraw=True))
    play = dict(frame=dict(duration=50, redraw=True), fromcurrent=True,
                transition=dict(duration=0))
    fig.update_layout(
        title="Protoni nel dipolo terrestre (unità: raggi terrestri)",
        scene=dict(aspectmode="data"),
        updatemenus=[dict(type="buttons", direction="left", x=0, y=0, buttons=[
            dict(label="Play", method="animate", args=[None, play]),
            dict(label="Pausa", method="animate", args=[[None], still])])],
        sliders=[dict(x=0.16, len=0.84, currentvalue=dict(prefix="t = "), steps=[
            dict(method="animate", label=f"{time[k]:.1f} s", args=[[str(k)], still])
            for k in ks])],
    )
    return fig


def figure_diagnostics(time, R, U, gamma):
    fig = make_subplots(rows=2, cols=2, subplot_titles=[
        "Piano meridiano (ρ, z) [RE]", "Latitudine magnetica [°], primi 10 s",
        "Errore relativo sull'energia (|u|²)", "Variazione di μ = p⊥²/2mB"])
    for i in range(R.shape[1]):
        ok = np.isfinite(R[:, i, 0])
        t, r, u = time[ok], R[ok, i], U[ok, i]
        rho = np.hypot(r[:, 0], r[:, 1])
        B = B_field(r)
        Bn = np.linalg.norm(B, axis=1)
        u2 = np.sum(u**2, axis=1)
        u_par = np.sum(u * B, axis=1) / Bn
        mu = M0 * (u2 - u_par**2) / (2 * Bn)
        d = max(1, len(t) // 5000)
        near = t <= 10
        kw = dict(name=f"P{i}", legendgroup=f"P{i}", mode="lines")
        curves = [(rho[::d] / RE, r[::d, 2] / RE, 1, 1),
                  (t[near], np.degrees(np.arctan2(r[near, 2], rho[near])), 1, 2),
                  (t[::d], np.abs(u2[::d] / u2[0] - 1), 2, 1),
                  (t[::d], mu[::d] / mu[0] - 1, 2, 2)]
        for j, (x, y, row, col) in enumerate(curves):
            fig.add_trace(go.Scatter(x=x, y=y, showlegend=j == 0, **kw), row, col)
    fig.update_yaxes(scaleanchor="x", row=1, col=1)
    fig.update_yaxes(exponentformat="e", row=2, col=1)
    fig.update_layout(height=800, title=f"Diagnostiche ({INTEGRATOR})")
    return fig


if __name__ == "__main__":
    time, R, U, gamma, speed, L, alpha, alive = simulate(PARTICLES)
    report(time, R, U, gamma, speed, L, alpha, alive)
    with open("simulation_meta.json", "w", encoding="utf-8") as f:
        json.dump(dict(particles=PARTICLES, T_sim=T_SIM, integrator=INTEGRATOR), f, indent=2)
    figure_3d(time, R).show()
    figure_diagnostics(time, R, U, gamma).show()
