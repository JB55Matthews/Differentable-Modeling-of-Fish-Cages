"""Fish farm cage model coupled to the 3D hydrodynamic solver.

Cylindrical net-pen cage anchored to the seabed by mooring lines.
The cage is passive (no feedback on flow) — it responds to drag forces
from the 3D velocity field and restoring forces from mooring springs.

All state is plain JAX arrays for compatibility with jax.lax.scan.
"""
import jax.numpy as jnp


# ---------------------------------------------------------------------------
# Cage geometry creation (called once at init, outside JIT)
# ---------------------------------------------------------------------------

def create_cage(center_x, center_y, radius, draft, n_circ=16, n_depth=4,
                n_anchors=6, anchor_radius=None, water_depth=5.0):
    """Create cage geometry and return initial state arrays.

    Returns dict with:
      positions: (n_nodes, 3) initial node positions
      velocities: (n_nodes, 3) initial velocities (zeros)
      anchor_pos: (n_anchors, 3) fixed anchor positions on seabed
      rest_lengths: (n_anchors,) rest length of each mooring line
      anchor_node_ids: (n_anchors,) which waterline node each anchor connects to
      params: dict of scalar cage parameters
    """
    if anchor_radius is None:
        anchor_radius = radius * 1.5

    theta = jnp.linspace(0, 2 * jnp.pi, n_circ, endpoint=False)
    z_levels = jnp.linspace(0, -draft, n_depth)

    theta_grid, z_grid = jnp.meshgrid(theta, z_levels)
    theta_flat = theta_grid.flatten()
    z_flat = z_grid.flatten()

    x = center_x + radius * jnp.cos(theta_flat)
    y = center_y + radius * jnp.sin(theta_flat)
    positions = jnp.stack([x, y, z_flat], axis=-1)
    velocities = jnp.zeros_like(positions)

    # Anchor positions on seabed
    anchor_theta = jnp.linspace(0, 2 * jnp.pi, n_anchors, endpoint=False)
    ax = center_x + anchor_radius * jnp.cos(anchor_theta)
    ay = center_y + anchor_radius * jnp.sin(anchor_theta)
    az = jnp.full(n_anchors, -water_depth)
    anchor_pos = jnp.stack([ax, ay, az], axis=-1)

    # Each anchor connects to nearest waterline node (top ring)
    anchor_node_ids = jnp.arange(n_anchors) * (n_circ // n_anchors)
    anchor_node_ids = jnp.clip(anchor_node_ids, 0, n_circ - 1)

    # Rest lengths = initial distance from anchor to connected node
    connected = positions[anchor_node_ids]
    rest_lengths = jnp.linalg.norm(connected - anchor_pos, axis=-1)

    params = {
        'n_circ': n_circ,
        'n_depth': n_depth,
        'n_anchors': n_anchors,
        'radius': radius,
        'draft': draft,
        'center_x': center_x,
        'center_y': center_y,
        'net_solidity': 0.2,
        'drag_cd': 1.2,
        'stiffness': 800.0,
        'damping': 5.0,
        'mass_per_node': 50.0,
    }

    return {
        'positions': positions,
        'velocities': velocities,
        'anchor_pos': anchor_pos,
        'rest_lengths': rest_lengths,
        'anchor_node_ids': anchor_node_ids,
        'params': params,
    }


# ---------------------------------------------------------------------------
# Flow interpolation
# ---------------------------------------------------------------------------

def interpolate_flow(sim_state, sim_params, cage_positions):
    """C-grid-aware interpolation of 3D flow at cage node positions.

    On a C-grid, u lives at x-faces (x = i*dx) and v lives at y-faces
    (y = j*dy), while eta/h are at cell centers (x = (i+0.5)*dx).
    We interpolate properly accounting for these offsets.
    """
    x = cage_positions[:, 0]
    y = cage_positions[:, 1]
    z = cage_positions[:, 2]

    # Cell-center indices for eta/h (centers at x=(i+0.5)*dx, y=(j+0.5)*dy)
    xi_c = jnp.clip((x / sim_params.dx - 0.5).astype(int), 0, sim_params.nx - 1)
    yi_c = jnp.clip((y / sim_params.dy - 0.5).astype(int), 0, sim_params.ny - 1)

    local_h = sim_state.h[yi_c, xi_c]
    local_eta = sim_state.eta[yi_c, xi_c]
    D = jnp.maximum(local_h + local_eta, 0.01)

    sigma = jnp.clip((z - local_eta) / D, -1.0, 0.0)
    ki = jnp.clip((-sigma * sim_params.nz - 0.5).astype(int), 0, sim_params.nz - 1)

    # u lives at x-faces: x = i*dx, so u-index = round(x/dx)
    xi_u = jnp.clip((x / sim_params.dx + 0.5).astype(int), 0, sim_params.nx)
    u_vals = sim_state.u[ki, yi_c, xi_u]

    # v lives at y-faces: y = j*dy, so v-index = round(y/dy)
    yi_v = jnp.clip((y / sim_params.dy + 0.5).astype(int), 0, sim_params.ny)
    v_vals = sim_state.v[ki, yi_v, xi_c]

    # omega at cell centers (layer interfaces)
    ki_o = jnp.clip(ki, 0, sim_params.nz)
    w_vals = sim_state.omega[ki_o, yi_c, xi_c] * D

    return jnp.stack([u_vals, v_vals, w_vals], axis=-1)


# ---------------------------------------------------------------------------
# Force computation
# ---------------------------------------------------------------------------

def compute_drag_force(cage_positions, cage_velocities, flow_velocity, cage_params):
    """Hydrodynamic drag: F = 0.5 * rho * Cd * A_node * |u_rel| * u_rel"""
    rho = 1025.0
    u_rel = flow_velocity - cage_velocities
    speed = jnp.linalg.norm(u_rel, axis=-1, keepdims=True)

    n_nodes = cage_positions.shape[0]
    circumference = 2 * jnp.pi * cage_params['radius']
    total_area = circumference * cage_params['draft'] * cage_params['net_solidity']
    area_per_node = total_area / n_nodes

    return 0.5 * rho * cage_params['drag_cd'] * area_per_node * speed * u_rel


def compute_mooring_force(cage_positions, anchor_pos, anchor_node_ids,
                          rest_lengths, stiffness, n_circ):
    """Linear spring mooring forces on waterline nodes."""
    n_nodes = cage_positions.shape[0]
    waterline_nodes = cage_positions[:n_circ]

    connected = waterline_nodes[anchor_node_ids]
    disp = connected - anchor_pos
    dist = jnp.linalg.norm(disp, axis=-1, keepdims=True)
    direction = disp / jnp.maximum(dist, 1e-6)

    extension = jnp.maximum(dist - rest_lengths[:, None], 0.0)
    force_on_node = -stiffness * extension * direction

    forces = jnp.zeros((n_nodes, 3))
    forces = forces.at[anchor_node_ids].add(force_on_node)
    return forces


# ---------------------------------------------------------------------------
# Time integration
# ---------------------------------------------------------------------------

def cage_step(positions, velocities, flow_velocity, cage_params,
              anchor_pos, anchor_node_ids, rest_lengths, dt):
    """Advance cage one timestep (forward Euler). Returns (new_pos, new_vel)."""
    drag = compute_drag_force(positions, velocities, flow_velocity, cage_params)
    mooring = compute_mooring_force(
        positions, anchor_pos, anchor_node_ids,
        rest_lengths, cage_params['stiffness'], cage_params['n_circ']
    )
    damping_force = -cage_params['damping'] * velocities

    # Buoyancy restoring: keep nodes near their target z-level
    n_circ = cage_params['n_circ']
    n_depth = cage_params['n_depth']
    z_targets = jnp.repeat(
        jnp.linspace(0, -cage_params['draft'], n_depth), n_circ
    )
    z_restore = -50.0 * (positions[:, 2] - z_targets)
    buoyancy = jnp.zeros_like(positions).at[:, 2].set(z_restore)

    total_force = drag + mooring + damping_force + buoyancy
    accel = total_force / cage_params['mass_per_node']

    new_vel = velocities + dt * accel
    # Stability clamp
    speed = jnp.linalg.norm(new_vel, axis=-1, keepdims=True)
    new_vel = jnp.where(speed > 2.0, new_vel * 2.0 / speed, new_vel)

    new_pos = positions + dt * new_vel
    return new_pos, new_vel


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(positions, initial_positions, anchor_pos, anchor_node_ids,
                    rest_lengths, n_circ, stiffness):
    """Displacement and mooring tension metrics."""
    disp = positions - initial_positions
    max_disp = jnp.max(jnp.linalg.norm(disp, axis=-1))
    rms_disp = jnp.sqrt(jnp.mean(jnp.sum(disp**2, axis=-1)))

    waterline = positions[:n_circ]
    connected = waterline[anchor_node_ids]
    dist = jnp.linalg.norm(connected - anchor_pos, axis=-1)
    extensions = jnp.maximum(dist - rest_lengths, 0.0)
    max_tension = jnp.max(extensions * stiffness)

    return max_disp, rms_disp, max_tension
