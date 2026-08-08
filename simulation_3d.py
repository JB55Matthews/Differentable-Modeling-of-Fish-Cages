"""3D Hydrostatic Shallow Water Simulation with Topology Optimization.

Domain is fully submerged (no dry land). A soliton wave propagates through
a build zone toward a fish farm facility zone. The optimizer places material
in the build zone to reduce wave energy at the facility.

Includes fish farm cage dynamics: a cylindrical net pen anchored to the seabed
responds to hydrodynamic drag from the 3D flow field.
"""
from functools import partial

import jax
import jax.numpy as jnp
from jax.scipy.signal import convolve2d
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.collections import LineCollection
import optax

from sim_params_3d import SimParams3D
from sim_state_3d import SimState3D
from solver_3d import Solver3D
from fish_farm import (
    create_cage, interpolate_flow, cage_step, compute_metrics
)


# --- Domain Configuration ---
NX, NY, NZ = 150, 60, 5
DX, DY = 1.0, 1.0
DT = 0.002
G = 9.81
H0 = 5.0

# --- Zones ---
BUILD_START_X, BUILD_END_X = 50, 90
FACILITY_X_START, FACILITY_X_END = 100, 130
FACILITY_Y_START, FACILITY_Y_END = 20, 40

BUILD_ZONE = jnp.zeros((NY, NX)).at[:, BUILD_START_X:BUILD_END_X].set(1.0)
IMPACT_MASK = jnp.zeros((NY, NX)).at[
    FACILITY_Y_START:FACILITY_Y_END, FACILITY_X_START:FACILITY_X_END
].set(1.0)

# --- Topology Optimization ---
MAX_HEIGHT = 3.0
TARGET_VOLUME = 400.0

# --- Fish Farm Configuration ---
CAGE_CENTER_X = 115.0
CAGE_CENTER_Y = 30.0
CAGE_RADIUS = 5.0
CAGE_DRAFT = 3.0
CAGE_N_CIRC = 16
CAGE_N_DEPTH = 4
CAGE_N_ANCHORS = 6


def create_params():
    return SimParams3D(
        nx=NX, ny=NY, nz=NZ,
        dx=DX, dy=DY, dt=DT, g=G,
        nu_v=0.001,
        nu_h=0.1,
    )


@jax.jit
def build_bathymetry():
    """Linear slope: H0 at x=0, 0.5m at x=NX."""
    x_grid = jnp.arange(NX) * DX
    min_depth = 0.5
    h_profile = H0 - (H0 - min_depth) * x_grid / ((NX - 1) * DX)
    return jnp.broadcast_to(h_profile, (NY, NX)).copy()


def create_initial_state(params):
    h_static = build_bathymetry()
    return SimState3D.create(nx=NX, ny=NY, nz=NZ).replace(h=h_static)


@partial(jax.jit, static_argnums=(1,))
def init_soliton_3d(state, params, amplitude=1.0, x0=20.0):
    """Soliton wave with depth-uniform velocity profile."""
    x_c = (jnp.arange(NX) + 0.5) * DX
    X_c, _ = jnp.meshgrid(x_c, jnp.arange(NY) * DY)
    k = jnp.sqrt(3.0 * amplitude / (4.0 * H0**3))
    c = jnp.sqrt(G * (H0 + amplitude))
    eta = amplitude * (1.0 / jnp.cosh(k * (X_c - x0)))**2

    x_u = jnp.arange(NX + 1) * DX
    X_u, _ = jnp.meshgrid(x_u, jnp.arange(NY) * DY)
    eta_u = amplitude * (1.0 / jnp.cosh(k * (X_u - x0)))**2
    u_val = c * eta_u / (H0 + eta_u)

    u_3d = jnp.broadcast_to(u_val[None, :, :], (params.nz, NY, NX + 1)).copy()
    return state.replace(eta=eta, u=u_3d)


# =============================================================================
# Forward Simulation with Fish Farm
# =============================================================================

def run_simulation(steps=8000, save_interval=200):
    """Run forward simulation with fish farm cage dynamics."""
    params = create_params()
    solver = Solver3D(params)
    state = create_initial_state(params)
    state = init_soliton_3d(state, params)

    # Initialize fish farm cage
    h_at_cage = float(H0 - (H0 - 0.5) * CAGE_CENTER_X / ((NX - 1) * DX))
    cage = create_cage(
        center_x=CAGE_CENTER_X, center_y=CAGE_CENTER_Y,
        radius=CAGE_RADIUS, draft=CAGE_DRAFT,
        n_circ=CAGE_N_CIRC, n_depth=CAGE_N_DEPTH,
        n_anchors=CAGE_N_ANCHORS, anchor_radius=CAGE_RADIUS * 1.8,
        water_depth=h_at_cage
    )
    cage_pos = cage['positions']
    cage_vel = cage['velocities']
    initial_cage_pos = cage_pos.copy()

    print(f"Running 3D simulation: {NX}x{NY}x{NZ} grid, {steps} steps")
    print(f"  dt={DT}, dx={DX}, H0={H0}")
    print(f"  Fish farm at ({CAGE_CENTER_X}, {CAGE_CENTER_Y}), r={CAGE_RADIUS}, "
          f"{CAGE_N_ANCHORS} anchors, draft={CAGE_DRAFT}m")

    snapshots = []
    cage_history = []

    # Sub-step the cage multiple times per flow save for smoothness
    # But we update cage every flow chunk for efficiency
    cage_substeps = 10  # cage updates per save_interval

    @partial(jax.jit, static_argnums=(1,))
    def multi_step(state, n_steps):
        def body(carry, _):
            s = solver.step(carry)
            return s, None
        final_state, _ = jax.lax.scan(body, state, None, length=n_steps)
        return final_state

    @partial(jax.jit, static_argnums=(3,))
    def advance_cage(pos, vel, sim_state, n_sub):
        """Advance cage dynamics with sub-stepping."""
        sub_dt = (save_interval * DT) / n_sub
        def cage_body(carry, _):
            p, v = carry
            flow = interpolate_flow(sim_state, params, p)
            p_new, v_new = cage_step(
                p, v, flow, cage['params'],
                cage['anchor_pos'], cage['anchor_node_ids'],
                cage['rest_lengths'], sub_dt
            )
            return (p_new, v_new), None
        (p_final, v_final), _ = jax.lax.scan(cage_body, (pos, vel), None, length=n_sub)
        return p_final, v_final

    n_chunks = steps // save_interval
    for chunk in range(n_chunks):
        state = multi_step(state, save_interval)

        # Advance cage dynamics
        cage_pos, cage_vel = advance_cage(cage_pos, cage_vel, state, cage_substeps)

        # Compute cage metrics
        max_d, rms_d, max_t = compute_metrics(
            cage_pos, initial_cage_pos,
            cage['anchor_pos'], cage['anchor_node_ids'],
            cage['rest_lengths'], cage['params']['n_circ'],
            cage['params']['stiffness']
        )

        snapshots.append({
            'eta': np.array(state.eta),
            'u_all': np.array(state.u),
            'v_all': np.array(state.v),
            'omega': np.array(state.omega),
            'step': (chunk + 1) * save_interval,
        })
        cage_history.append({
            'positions': np.array(cage_pos),
            'velocities': np.array(cage_vel),
            'max_disp': float(max_d),
            'rms_disp': float(rms_d),
            'max_tension': float(max_t),
            'step': (chunk + 1) * save_interval,
        })

        max_eta = float(jnp.max(jnp.abs(state.eta)))
        max_u = float(jnp.max(jnp.abs(state.u)))
        print(f"  Step {(chunk+1)*save_interval:5d} | max|eta|={max_eta:.4f} | "
              f"max|u|={max_u:.4f} | cage disp={float(max_d):.4f}m")

        if max_eta > 50.0 or jnp.isnan(max_eta):
            print("  DIVERGED — stopping.")
            snapshots.pop()
            cage_history.pop()
            break

    return snapshots, cage_history, cage, initial_cage_pos, params


# =============================================================================
# Topology Optimization
# =============================================================================

def run_topology_optimization_3d(steps=8000, epochs=100):
    """Topology optimization — minimize wave energy at the facility."""
    params = create_params()
    solver = Solver3D(params)
    base_state = create_initial_state(params)

    print(f"--- 3D Topology Optimization ---")
    print(f"  Grid: {NX}x{NY}x{NZ}, Steps: {steps}, Epochs: {epochs}")

    SMOOTH_KERNEL = jnp.array([
        [1, 4,  7,  4,  1],
        [4, 16, 26, 16, 4],
        [7, 26, 41, 26, 7],
        [4, 16, 26, 16, 4],
        [1, 4,  7,  4,  1]
    ]) / 273.0

    @jax.checkpoint
    def step_fn(state, _):
        next_state = solver.step(state)
        wave_energy = next_state.eta ** 2
        return next_state, wave_energy

    def loss_fn(logits):
        raw_density = jax.nn.sigmoid(logits) * BUILD_ZONE
        density = convolve2d(raw_density, SMOOTH_KERNEL, mode='same')
        h_added = (density ** 3) * MAX_HEIGHT
        modified_h = jnp.maximum(base_state.h - h_added, 0.5)

        state_init = init_soliton_3d(
            base_state.replace(h=modified_h), params, x0=20.0
        )
        _, energy_hist = jax.lax.scan(step_fn, state_init, None, length=steps)

        impact_loss = jnp.sum(energy_hist * IMPACT_MASK) * 0.01
        current_volume = jnp.sum(density * MAX_HEIGHT * DX * DY)
        vol_penalty = jnp.abs((current_volume - TARGET_VOLUME) / TARGET_VOLUME)
        total_loss = impact_loss + (150.0 * vol_penalty)

        return jnp.nan_to_num(total_loss, nan=1e9), (h_added, impact_loss, current_volume)

    init_logits = jnp.ones((NY, NX)) * -3.0
    init_logits = init_logits.at[10:50, BUILD_START_X+10:BUILD_END_X-10].set(1.0)

    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adam(optax.cosine_decay_schedule(0.05, decay_steps=epochs, alpha=0.01))
    )

    @jax.jit
    def train_step(logits, opt_state):
        (loss, (h_added, impact, vol)), grads = jax.value_and_grad(loss_fn, has_aux=True)(logits)
        max_grad = jnp.max(jnp.abs(grads))
        updates, opt_state = optimizer.update(grads, opt_state, logits)
        logits = optax.apply_updates(logits, updates)
        return logits, opt_state, loss, h_added, impact, vol, max_grad

    opt_state = optimizer.init(init_logits)
    curr_logits = init_logits
    history = {'h_added': [], 'impact': [], 'volume': []}

    for i in range(epochs):
        curr_logits, opt_state, loss, h_added, impact, vol, max_grad = train_step(curr_logits, opt_state)
        history['impact'].append(float(impact))
        history['volume'].append(float(vol))
        history['h_added'].append(np.array(h_added))
        if i % 10 == 0:
            print(f"  Iter {i:03d} | Loss: {loss:.2e} | Impact: {impact:.2e} | "
                  f"Vol: {vol:.1f} | MaxGrad: {max_grad:.2e}")

    return history, base_state


# =============================================================================
# Visualization
# =============================================================================

def plot_optimization_results(history, base_state):
    """Plot topology optimization results."""
    import matplotlib.patches as patches

    fig = plt.figure(figsize=(15, 8))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.2, 1])

    final_h_added = history['h_added'][-1]

    ax_topo = fig.add_subplot(gs[0, 0])
    ax_topo.set_title("Final topography (elevation)")
    im1 = ax_topo.imshow(-np.array(base_state.h) + final_h_added, cmap='terrain',
                          origin='lower', vmin=-6, vmax=2, aspect='auto')
    ax_topo.axvline(BUILD_START_X, color='white', linestyle=':', label='Build zone')
    ax_topo.axvline(BUILD_END_X, color='white', linestyle=':')
    facility_patch = patches.Rectangle(
        (FACILITY_X_START, FACILITY_Y_START),
        FACILITY_X_END - FACILITY_X_START,
        FACILITY_Y_END - FACILITY_Y_START,
        linewidth=2, edgecolor='blue', facecolor='none', hatch='//', label='Facility'
    )
    ax_topo.add_patch(facility_patch)
    ax_topo.legend(loc='lower left')
    plt.colorbar(im1, ax=ax_topo, label='Elevation (m)')

    ax_mat = fig.add_subplot(gs[0, 1])
    ax_mat.set_title("Added material")
    im2 = ax_mat.imshow(final_h_added, cmap='Blues', origin='lower',
                         vmin=0, vmax=MAX_HEIGHT, aspect='auto')
    plt.colorbar(im2, ax=ax_mat, label='Added height (m)')

    ax_loss = fig.add_subplot(gs[1, 0])
    ax_loss.semilogy(history['impact'], 'k-', lw=2)
    ax_loss.set_title("Wave impact on facility zone")
    ax_loss.set_xlabel("Iteration")
    ax_loss.set_ylabel("Cumulative eta^2 energy")
    ax_loss.grid(True, alpha=0.3)

    ax_vol = fig.add_subplot(gs[1, 1])
    ax_vol.plot(history['volume'], 'b-', lw=2)
    ax_vol.axhline(TARGET_VOLUME, color='r', linestyle='--', label='Target volume')
    ax_vol.set_title("Material volume")
    ax_vol.set_xlabel("Iteration")
    ax_vol.set_ylabel("Volume (m^3)")
    ax_vol.legend()
    ax_vol.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("optimization_3d_results.png", dpi=150)
    plt.show()
    print("Saved: optimization_3d_results.png")


def visualize_3d_results(snapshots, cage_history, cage, initial_cage_pos, params):
    """Visualize simulation with fish farm cage dynamics."""
    n_snaps = len(snapshots)
    if n_snaps == 0:
        print("No snapshots to visualize.")
        return

    h_bathy = np.array(build_bathymetry())
    x = np.arange(NX) * DX
    nz = params.nz
    y_slice = NY // 2

    # Convert cage data
    anchor_pos = np.array(cage['anchor_pos'])
    init_pos = np.array(initial_cage_pos)
    cage_params = cage['params']

    def plot_xsection(ax, snap, cage_snap=None):
        """Cross-section with optional cage overlay."""
        u_xz = snap['u_all'][:, y_slice, :-1]
        eta_slice = snap['eta'][y_slice, :]
        h_slice = h_bathy[y_slice, :]
        D_slice = np.maximum(h_slice + eta_slice, 0.01)

        sigma_edges = -np.arange(nz + 1) / nz
        x_cell_edges = np.concatenate([x - DX/2, [x[-1] + DX/2]])
        D_edges = np.interp(x_cell_edges, x, D_slice)
        eta_edges = np.interp(x_cell_edges, x, eta_slice)
        z_edges = eta_edges[None, :] + sigma_edges[:, None] * D_edges[None, :]
        x_mesh = np.broadcast_to(x_cell_edges[None, :], z_edges.shape)

        vmax = max(np.abs(u_xz).max(), 0.01)
        im = ax.pcolormesh(x_mesh, z_edges, u_xz, cmap='RdBu_r',
                           vmin=-vmax, vmax=vmax, shading='flat')
        ax.fill_between(x, -h_slice, -H0 - 1, color='sienna', alpha=0.7)
        ax.plot(x, eta_slice, 'k-', lw=1.5)

        # Draw cage in cross-section (nodes near y_slice plane)
        if cage_snap is not None:
            pos = cage_snap['positions']
            cy = CAGE_CENTER_Y
            # Show nodes within 2m of the y-slice
            near_slice = np.abs(pos[:, 1] - y_slice * DY) < 2.0
            if near_slice.any():
                cage_x = pos[near_slice, 0]
                cage_z = pos[near_slice, 2]
                ax.scatter(cage_x, cage_z, c='lime', s=15, zorder=5,
                           edgecolors='darkgreen', linewidths=0.5)

            # Draw anchor points near slice
            for i in range(len(anchor_pos)):
                if abs(anchor_pos[i, 1] - y_slice * DY) < 3.0:
                    ax.plot(anchor_pos[i, 0], anchor_pos[i, 2], 'rv',
                            markersize=8, zorder=6)

        ax.set_xlabel("x (m)")
        ax.set_ylabel("z (m)")
        ax.set_ylim(-H0 - 0.5, 2)
        return im

    # --- Figure 1: Cross-sections at 6 times with cage ---
    n_show = min(6, n_snaps)
    indices = np.linspace(0, n_snaps - 1, n_show, dtype=int)
    fig1, axes1 = plt.subplots(2, 3, figsize=(18, 10))
    fig1.suptitle("Velocity cross-section at y=NY/2 (cage nodes in green)", fontsize=14)

    for idx, t_idx in enumerate(indices):
        ax = axes1.flat[idx]
        cage_snap = cage_history[t_idx] if t_idx < len(cage_history) else None
        im = plot_xsection(ax, snapshots[t_idx], cage_snap)
        ax.set_title(f"Step {snapshots[t_idx]['step']}")
        plt.colorbar(im, ax=ax, label='u (m/s)')

    for idx in range(n_show, 6):
        axes1.flat[idx].set_visible(False)

    plt.tight_layout()
    plt.savefig("sim3d_vertical_xsection.png", dpi=150)
    plt.show()

    # --- Figure 2: Plan view with cage at select times ---
    n_plan = min(4, n_snaps)
    plan_indices = np.linspace(0, n_snaps - 1, n_plan, dtype=int)
    fig2, axes2 = plt.subplots(1, n_plan, figsize=(5*n_plan, 5))
    if n_plan == 1:
        axes2 = [axes2]
    fig2.suptitle("Plan view: surface elevation + cage position", fontsize=14)

    for idx, t_idx in enumerate(plan_indices):
        ax = axes2[idx]
        eta = snapshots[t_idx]['eta']
        vmax = max(np.abs(eta).max(), 0.01)
        ax.imshow(eta, origin='lower', cmap='coolwarm', vmin=-vmax, vmax=vmax,
                  extent=[0, NX*DX, 0, NY*DY], aspect='equal')

        # Draw cage outline and anchors
        if t_idx < len(cage_history):
            pos = cage_history[t_idx]['positions']
            n_circ = cage_params['n_circ']
            # Top ring (waterline)
            top_ring = pos[:n_circ]
            ring_closed = np.vstack([top_ring, top_ring[:1]])
            ax.plot(ring_closed[:, 0], ring_closed[:, 1], 'g-', lw=2, label='Cage')

            # Draw mooring lines from anchor to connected node
            anchor_ids = np.array(cage['anchor_node_ids'])
            for ai in range(len(anchor_pos)):
                node_idx = int(anchor_ids[ai])
                ax.plot([anchor_pos[ai, 0], pos[node_idx, 0]],
                        [anchor_pos[ai, 1], pos[node_idx, 1]],
                        'r-', lw=1, alpha=0.7)
            ax.plot(anchor_pos[:, 0], anchor_pos[:, 1], 'rv', markersize=6)

            # Initial position (ghosted)
            init_top = init_pos[:n_circ]
            init_closed = np.vstack([init_top, init_top[:1]])
            ax.plot(init_closed[:, 0], init_closed[:, 1], 'g--', lw=1, alpha=0.4)

        ax.set_title(f"t = {snapshots[t_idx]['step']*DT:.1f} s")
        ax.set_xlim(90, 140)
        ax.set_ylim(15, 45)

    plt.tight_layout()
    plt.savefig("sim3d_cage_planview.png", dpi=150)
    plt.show()

    # --- Figure 3: Cage oscillation metrics over time ---
    if len(cage_history) > 1:
        fig3, (ax_d, ax_t) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        fig3.suptitle("Fish Farm Cage Dynamics", fontsize=14)

        times = [c['step'] * DT for c in cage_history]
        max_disps = [c['max_disp'] for c in cage_history]
        rms_disps = [c['rms_disp'] for c in cage_history]
        tensions = [c['max_tension'] for c in cage_history]

        ax_d.plot(times, max_disps, 'b-', lw=2, label='Max displacement')
        ax_d.plot(times, rms_disps, 'c--', lw=1.5, label='RMS displacement')
        ax_d.set_ylabel("Displacement (m)")
        ax_d.legend()
        ax_d.grid(True, alpha=0.3)

        ax_t.plot(times, tensions, 'r-', lw=2, label='Max mooring tension')
        ax_t.set_xlabel("Time (s)")
        ax_t.set_ylabel("Tension (N)")
        ax_t.legend()
        ax_t.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig("sim3d_cage_metrics.png", dpi=150)
        plt.show()

    # --- Figure 4: 3D perspective view of cage at peak displacement ---
    if len(cage_history) > 0:
        peak_idx = int(np.argmax([c['max_disp'] for c in cage_history]))
        plot_cage_3d(cage_history[peak_idx], cage, initial_cage_pos,
                     snapshots[peak_idx])

    print("\nSaved: sim3d_vertical_xsection.png, sim3d_cage_planview.png, "
          "sim3d_cage_metrics.png, sim3d_cage_3d.png")


def plot_cage_3d(cage_snap, cage, initial_cage_pos, flow_snap):
    """3D perspective view of the cage at a single timestep."""
    from mpl_toolkits.mplot3d import Axes3D
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')

    pos = cage_snap['positions']
    init_pos_np = np.array(initial_cage_pos)
    anchor_pos = np.array(cage['anchor_pos'])
    n_circ = cage['params']['n_circ']
    n_depth = cage['params']['n_depth']
    anchor_ids = np.array(cage['anchor_node_ids'])

    # Draw cage rings at each depth level
    for d in range(n_depth):
        ring = pos[d*n_circ:(d+1)*n_circ]
        ring_closed = np.vstack([ring, ring[:1]])
        ax.plot(ring_closed[:, 0], ring_closed[:, 1], ring_closed[:, 2],
                'g-', lw=1.5, alpha=0.8)

    # Vertical lines connecting rings
    for i in range(n_circ):
        vert = pos[i::n_circ]
        ax.plot(vert[:, 0], vert[:, 1], vert[:, 2], 'g-', lw=0.8, alpha=0.5)

    # Initial position (ghosted)
    for d in range(n_depth):
        ring = init_pos_np[d*n_circ:(d+1)*n_circ]
        ring_closed = np.vstack([ring, ring[:1]])
        ax.plot(ring_closed[:, 0], ring_closed[:, 1], ring_closed[:, 2],
                'g--', lw=0.8, alpha=0.3)

    # Mooring lines
    for ai in range(len(anchor_pos)):
        node_idx = int(anchor_ids[ai])
        ax.plot([anchor_pos[ai, 0], pos[node_idx, 0]],
                [anchor_pos[ai, 1], pos[node_idx, 1]],
                [anchor_pos[ai, 2], pos[node_idx, 2]],
                'r-', lw=1.5, alpha=0.8)

    # Anchors
    ax.scatter(anchor_pos[:, 0], anchor_pos[:, 1], anchor_pos[:, 2],
               c='red', s=60, marker='^', label='Anchors')

    # Cage nodes
    ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2],
               c='lime', s=10, alpha=0.6)

    # Seabed plane (local)
    h_at_cage = H0 - (H0 - 0.5) * CAGE_CENTER_X / ((NX - 1) * DX)
    xx = np.linspace(CAGE_CENTER_X - 15, CAGE_CENTER_X + 15, 10)
    yy = np.linspace(CAGE_CENTER_Y - 15, CAGE_CENTER_Y + 15, 10)
    XX, YY = np.meshgrid(xx, yy)
    ZZ = np.full_like(XX, -h_at_cage)
    ax.plot_surface(XX, YY, ZZ, alpha=0.15, color='sienna')

    # Water surface
    eta_local = flow_snap['eta']
    eta_at_cage = eta_local[int(CAGE_CENTER_Y), int(CAGE_CENTER_X)]
    ZZ_surf = np.full_like(XX, eta_at_cage)
    ax.plot_surface(XX, YY, ZZ_surf, alpha=0.1, color='cyan')

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(f"Fish Farm Cage — Step {cage_snap['step']}\n"
                 f"Max displacement: {cage_snap['max_disp']:.3f} m, "
                 f"Max tension: {cage_snap['max_tension']:.1f} N")
    ax.legend()

    plt.tight_layout()
    plt.savefig("sim3d_cage_3d.png", dpi=150)
    plt.show()


# =============================================================================
# Time evolution strip (unchanged from before)
# =============================================================================

def plot_time_evolution(snapshots, params):
    """Time evolution strip of velocity cross-sections."""
    n_snaps = len(snapshots)
    h_bathy = np.array(build_bathymetry())
    x = np.arange(NX) * DX
    nz = params.nz
    y_slice = NY // 2

    n_frames = min(n_snaps, 12)
    frame_indices = np.linspace(0, n_snaps - 1, n_frames, dtype=int)
    rows = (n_frames + 3) // 4
    fig, axes = plt.subplots(rows, 4, figsize=(20, 4*rows))
    fig.suptitle("Time evolution — u-velocity cross-section at y=NY/2", fontsize=14)
    if rows == 1:
        axes = axes[None, :]

    for idx, t_idx in enumerate(frame_indices):
        row, col = divmod(idx, 4)
        ax = axes[row, col]
        snap = snapshots[t_idx]
        u_xz = snap['u_all'][:, y_slice, :-1]
        eta_slice = snap['eta'][y_slice, :]
        h_slice = h_bathy[y_slice, :]

        sigma_edges = -np.arange(nz + 1) / nz
        x_cell_edges = np.concatenate([x - DX/2, [x[-1] + DX/2]])
        D_slice = np.maximum(h_slice + eta_slice, 0.01)
        D_edges = np.interp(x_cell_edges, x, D_slice)
        eta_edges = np.interp(x_cell_edges, x, eta_slice)
        z_edges = eta_edges[None, :] + sigma_edges[:, None] * D_edges[None, :]
        x_mesh = np.broadcast_to(x_cell_edges[None, :], z_edges.shape)

        ax.pcolormesh(x_mesh, z_edges, u_xz, cmap='RdBu_r',
                      vmin=-2.0, vmax=2.0, shading='flat')
        ax.fill_between(x, -h_slice, -H0 - 1, color='sienna', alpha=0.7)
        ax.plot(x, eta_slice, 'k-', lw=1)
        ax.set_title(f"t = {snap['step']*DT:.1f} s", fontsize=9)
        ax.set_ylim(-H0 - 0.5, 2)

    for idx in range(n_frames, rows * 4):
        row, col = divmod(idx, 4)
        axes[row, col].set_visible(False)

    plt.tight_layout()
    plt.savefig("sim3d_time_evolution.png", dpi=150)
    plt.show()


def plot_cgrid_verification():
    """Plot the C-grid staggering to visually confirm variable placement.

    Shows a zoomed-in 5x4 cell patch with:
      - eta/h at cell centers (blue squares)
      - u at x-faces (red right-arrows)
      - v at y-faces (green up-arrows)
      - omega at cell centers, layer interfaces (purple dots)
    Also shows a sigma-coordinate cross-section.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # --- Left panel: horizontal C-grid layout ---
    ax1.set_title("Arakawa C-Grid: Horizontal Variable Placement", fontsize=12)
    nx_show, ny_show = 5, 4

    # Draw cell edges
    for i in range(nx_show + 1):
        ax1.axvline(i, color='gray', lw=0.5, alpha=0.5)
    for j in range(ny_show + 1):
        ax1.axhline(j, color='gray', lw=0.5, alpha=0.5)

    # eta/h at cell centers: (i+0.5, j+0.5)
    for i in range(nx_show):
        for j in range(ny_show):
            ax1.plot(i + 0.5, j + 0.5, 's', color='blue', markersize=10)
    ax1.plot([], [], 's', color='blue', markersize=10, label=r'$\eta$, h (cell center)')

    # u at x-faces: (i, j+0.5) for i=0..nx
    for i in range(nx_show + 1):
        for j in range(ny_show):
            ax1.annotate('', xy=(i + 0.12, j + 0.5), xytext=(i - 0.12, j + 0.5),
                         arrowprops=dict(arrowstyle='->', color='red', lw=1.5))
    ax1.plot([], [], 'r-', lw=2, label='u (x-face)')

    # v at y-faces: (i+0.5, j) for j=0..ny
    for i in range(nx_show):
        for j in range(ny_show + 1):
            ax1.annotate('', xy=(i + 0.5, j + 0.12), xytext=(i + 0.5, j - 0.12),
                         arrowprops=dict(arrowstyle='->', color='green', lw=1.5))
    ax1.plot([], [], 'g-', lw=2, label='v (y-face)')

    # Annotate array shapes
    ax1.text(nx_show + 0.3, ny_show - 0.5,
             f"Shapes:\n  eta: (ny, nx)\n  u: (nz, ny, nx+1)\n  v: (nz, ny+1, nx)\n  omega: (nz+1, ny, nx)",
             fontsize=9, family='monospace', va='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    ax1.set_xlim(-0.3, nx_show + 3.5)
    ax1.set_ylim(-0.3, ny_show + 0.3)
    ax1.set_xlabel("x index")
    ax1.set_ylabel("y index")
    ax1.set_aspect('equal')
    ax1.legend(loc='upper left', fontsize=9)

    # --- Right panel: vertical sigma-coordinate layout ---
    ax2.set_title("Sigma-Coordinate Vertical Layout", fontsize=12)
    nz_show = 5
    nx_vert = 4

    # Cell edges in x
    for i in range(nx_vert + 1):
        ax2.axvline(i, color='gray', lw=0.5, alpha=0.5)

    # Layer interfaces (where omega lives)
    sigma_interfaces = np.linspace(0, -1, nz_show + 1)
    for k, s in enumerate(sigma_interfaces):
        ax2.axhline(s, color='gray', lw=0.5, alpha=0.3)
        # omega at interfaces, cell centers
        for i in range(nx_vert):
            ax2.plot(i + 0.5, s, 'o', color='purple', markersize=5, alpha=0.7)

    ax2.plot([], [], 'o', color='purple', markersize=5, label=r'$\omega$ (interface, center)')

    # Layer centers (where u, v live vertically)
    sigma_centers = (sigma_interfaces[:-1] + sigma_interfaces[1:]) / 2
    for k, s in enumerate(sigma_centers):
        for i in range(nx_vert + 1):
            ax2.annotate('', xy=(i + 0.08, s), xytext=(i - 0.08, s),
                         arrowprops=dict(arrowstyle='->', color='red', lw=1.2))
    ax2.plot([], [], 'r-', lw=2, label='u (layer center, x-face)')

    # Labels
    ax2.set_xlabel("x index")
    ax2.set_ylabel(r"$\sigma$ (0=surface, -1=bottom)")
    ax2.set_xlim(-0.3, nx_vert + 0.5)
    ax2.set_ylim(-1.1, 0.1)
    ax2.legend(loc='lower right', fontsize=9)

    # Annotate
    ax2.text(nx_vert + 0.1, -0.1,
             "dsigma = 1/nz\n"
             "Surface: sigma=0\n"
             "Bottom: sigma=-1",
             fontsize=9, family='monospace', va='top')

    plt.tight_layout()
    plt.savefig("cgrid_verification.png", dpi=150)
    plt.show()
    print("Saved: cgrid_verification.png")


if __name__ == "__main__":
    import sys

    mode = sys.argv[1] if len(sys.argv) > 1 else "sim"

    if mode == "sim":
        snapshots, cage_history, cage, initial_cage_pos, params = run_simulation(
            steps=8000, save_interval=200
        )
        visualize_3d_results(snapshots, cage_history, cage, initial_cage_pos, params)
        plot_time_evolution(snapshots, params)
    elif mode == "opt":
        history, base_state = run_topology_optimization_3d(steps=8000, epochs=100)
        plot_optimization_results(history, base_state)
    elif mode == "grid":
        plot_cgrid_verification()
    else:
        print(f"Usage: python simulation_3d.py [sim|opt|grid]")
