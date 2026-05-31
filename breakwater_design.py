from functools import partial

import jax
import jax.numpy as jnp
from jax.scipy.signal import convolve2d
import numpy as np
import optax
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches

from sim_params import SimParams
from sim_state import SimState
from solver import Solver

# --- Configuration ---
NX, NY = 200, 80
DX, DY = 1.0, 1.0
DT = 0.0025
STEPS = 10000
EPOCHS = 1
G = 9.81
H0 = 4.0

# Topology optimization parameters
MAX_HEIGHT = 2.5
TARGET_VOLUME = 500.0  # Max total material to distribute

# Zones
BUILD_START_X, BUILD_END_X = 80, 140
PROTECT_START_X = 160

# Masks
BUILD_ZONE = jnp.zeros((NY, NX)).at[:, BUILD_START_X:BUILD_END_X].set(1.0)

# Measure the wave impact in the shallow water just before the wall
IMPACT_START_X = 140
IMPACT_END_X = 160
# Protect a specific target in the center of the coastline
FACILITY_Y_START, FACILITY_Y_END = 30, 50
IMPACT_MASK = jnp.zeros((NY, NX)).at[FACILITY_Y_START:FACILITY_Y_END, IMPACT_START_X:IMPACT_END_X].set(1.0)

# A standard 5x5 Gaussian-like blur kernel
SMOOTH_KERNEL = jnp.array([
    [1, 4,  7,  4,  1],
    [4, 16, 26, 16, 4],
    [7, 26, 41, 26, 7],
    [4, 16, 26, 16, 4],
    [1, 4,  7,  4,  1]
]) / 273.0

@jax.jit
def build_beach_bathymetry():
    x_grid = jnp.arange(NX) * DX

    # Slope starts flat at H0, then slopes up to the protected area
    slope_start_idx = 50
    slope_end_idx = PROTECT_START_X
    slope_val = (H0 - (-1.0)) / ((slope_end_idx - slope_start_idx) * DX)

    h_profile = jnp.where(
        x_grid < slope_start_idx * DX,
        H0,
        H0 - slope_val * (x_grid - slope_start_idx * DX)
    )

    h_static = jnp.broadcast_to(h_profile, (NY, NX)).copy()

    # Protected structure (e.g., a high sea wall marking the inland zone)
    return h_static.at[:, PROTECT_START_X:].set(-2.0)

def get_beach_state():
    params = SimParams(dx=DX, dy=DY, dt=DT, g=G)
    h_static = build_beach_bathymetry()

    return SimState.create(nx=NX, ny=NY).replace(h=h_static), params

@jax.jit
def init_soliton(state, amplitude=1.2):
    x_c = (jnp.arange(NX) + 0.5) * DX
    X_c, _ = jnp.meshgrid(x_c, jnp.arange(NY) * DY)
    k = jnp.sqrt(3.0 * amplitude / (4.0 * H0**3))
    c = jnp.sqrt(G * (H0 + amplitude))
    eta = amplitude * (1.0 / jnp.cosh(k * (X_c - 30.0)))**2

    x_u = jnp.arange(NX + 1) * DX
    X_u, _ = jnp.meshgrid(x_u, jnp.arange(NY) * DY)
    eta_u = amplitude * (1.0 / jnp.cosh(k * (X_u - 30.0)))**2
    u_val = c * eta_u / (H0 + eta_u)
    return state.replace(zeta=eta, u=u_val)

def run_topology_optimization():
    print("--- Continuous topology optimization ---")
    base_state, params = get_beach_state()

    solver = Solver(params)
    state_init = init_soliton(base_state)

    @jax.checkpoint
    def step_fn(carry, _):
        state, impact_sum = carry
        next_state = solver.step(state)
        # Use zeta^2 (potential energy proxy) instead of depth D
        # This provides a non-zero gradient whenever the wave reaches the shallow zone
        wave_energy = next_state.zeta ** 2
        impact_sum = impact_sum + jnp.sum(wave_energy * IMPACT_MASK)
        return (next_state, impact_sum), None

    def loss_fn(logits):
        # Calculate linear density (0.0 to 1.0)
        raw_density = jax.nn.sigmoid(logits) * BUILD_ZONE

        # Apply Density Filter
        density = convolve2d(raw_density, SMOOTH_KERNEL, mode='same')

        # Physical height uses density^3
        h_added = (density ** 3) * MAX_HEIGHT

        # Geometry Modification
        state_sim = state_init.replace(h=state_init.h - h_added)

        # Simulate Forward
        impact_init = jnp.array(0.0, dtype=state_sim.zeta.dtype)
        (_, impact_sum), _ = jax.lax.scan(step_fn, (state_sim, impact_init), None, length=STEPS)

        # Objectives
        impact_loss = impact_sum * 0.01

        # Constraint
        current_volume = jnp.sum(density * MAX_HEIGHT * DX * DY)
        # Constraint: Absolute error keeps constant gradient pressure
        vol_error_ratio = (current_volume - TARGET_VOLUME) / TARGET_VOLUME
        vol_penalty = jnp.abs(vol_error_ratio)

        # Add volume penalty
        total_loss = impact_loss + (150.0 * vol_penalty)

        return jnp.nan_to_num(total_loss, nan=1e9), (h_added, impact_loss, current_volume)

    # Initialize flat logits (-3.0 means roughly zero initial material)
    init_logits = jnp.ones((NY, NX)) * -3.0

    # Place a solid block in the build zone in front of the facility (logits = 1.0)
    # Density will be high enough here to act as a wall from iteration 0
    init_logits = init_logits.at[15:65, BUILD_START_X+10:BUILD_END_X-10].set(1.0)

    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adam(optax.cosine_decay_schedule(0.05, decay_steps=EPOCHS, alpha=0.01))
    )

    loss_and_grad = jax.value_and_grad(loss_fn, has_aux=True)

    def train_step(logits, opt_state):
        (loss, (h_added, impact, vol)), grads = loss_and_grad(logits)
        max_grad = jnp.max(jnp.abs(grads))
        updates, opt_state = optimizer.update(grads, opt_state, logits)
        logits = optax.apply_updates(logits, updates)
        return logits, opt_state, loss, h_added, impact, vol, max_grad

    @partial(jax.jit, donate_argnums=(0, 1))
    def optimize_epochs(logits, opt_state):
        def epoch_step(carry, _):
            logits, opt_state = carry
            logits, opt_state, loss, h_added, impact, vol, max_grad = train_step(logits, opt_state)
            return (logits, opt_state), (loss, h_added, impact, vol, max_grad)

        (logits, opt_state), history = jax.lax.scan(
            epoch_step,
            (logits, opt_state),
            None,
            length=EPOCHS
        )
        loss_hist, h_added_hist, impact_hist, volume_hist, max_grad_hist = history
        return logits, opt_state, loss_hist, h_added_hist, impact_hist, volume_hist, max_grad_hist

    opt_state = optimizer.init(init_logits)
    _, _, loss_hist, h_added_hist, impact_hist, volume_hist, max_grad_hist = optimize_epochs(
        init_logits,
        opt_state
    )

    for i in range(0, EPOCHS, 10):
        loss = loss_hist[i]
        impact = impact_hist[i]
        vol = volume_hist[i]
        max_grad = max_grad_hist[i]
        print(f"Iter {i:03d} | Loss: {loss:.2e} | Impact: {impact:.2e} | Vol: {vol:.1f} | Max Grad: {max_grad:.2e}")

    history = {'h_added': h_added_hist, 'impact': impact_hist, 'volume': volume_hist}
    return history, base_state

def plot_topology_results(history, base_state):
    fig = plt.figure(figsize=(15, 8))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.2, 1])

    final_h_added = np.array(history['h_added'][-1])

    # Initial vs Final Bathymetry
    ax_init = fig.add_subplot(gs[0, 0])
    ax_init.set_title("Final beach topography")
    # Base h is positive down, invert for visual elevation
    im1 = ax_init.imshow(-np.array(base_state.h) + final_h_added, cmap='terrain', origin='lower', vmin=-4, vmax=2)
    ax_init.axvline(PROTECT_START_X, color='blue', linestyle='--', label='Coastline')
    ax_init.axvline(BUILD_START_X, color='white', linestyle=':', label='Build zone')
    ax_init.axvline(BUILD_END_X, color='white', linestyle=':')
    facility_patch = patches.Rectangle(
        (IMPACT_START_X, FACILITY_Y_START),
        IMPACT_END_X - IMPACT_START_X,
        FACILITY_Y_END - FACILITY_Y_START,
        linewidth=2, edgecolor='blue', facecolor='none', hatch='//', label=r'$\Omega_{\rm facility}$'
    )
    ax_init.add_patch(facility_patch)
    ax_init.legend(loc='lower left')
    plt.colorbar(im1, ax=ax_init, label='Elevation (m)')

    ax_final = fig.add_subplot(gs[0, 1])
    ax_final.set_title("Added material")


    # Plot just the added material, using a colormap that highlights zero vs non-zero
    im2 = ax_final.imshow(final_h_added, cmap='Blues', origin='lower', vmin=0, vmax=MAX_HEIGHT)
    ax_final.axvline(PROTECT_START_X, color='blue', linestyle='--')
    plt.colorbar(im2, ax=ax_final, label='Added height (m)')

    # Loss curves
    ax_loss = fig.add_subplot(gs[1, 0])
    ax_loss.semilogx(history['impact'], 'k-', lw=2)
    ax_loss.set_title("Wave impact on protected zone")
    ax_loss.set_xlabel("Iteration")
    ax_loss.set_ylabel(r"Cumulative water volume (m$^3$)")
    ax_loss.grid(True, alpha=0.3)

    ax_vol = fig.add_subplot(gs[1, 1])
    ax_vol.plot(history['volume'], 'b-', lw=2)
    ax_vol.axhline(TARGET_VOLUME, color='r', linestyle='--', label='Target volume')
    ax_vol.set_title("Material volume distributed")
    ax_vol.set_xlabel("Iteration")
    ax_vol.set_ylabel(r"Volume (m$^3$)")
    ax_vol.legend()
    ax_vol.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("breakwater_design_topological_optimization.png", dpi=150)
    plt.show()

if __name__ == "__main__":
    hist, base = run_topology_optimization()
    plot_topology_results(hist, base)
