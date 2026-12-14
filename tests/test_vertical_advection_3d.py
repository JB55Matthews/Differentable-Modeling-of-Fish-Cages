import unittest

import jax.numpy as jnp
import numpy as np

from kernels_3d import Kernels3D
from sim_params_3d import SimParams3D
from sim_state_3d import SimState3D


class VerticalAdvectionTest(unittest.TestCase):
    def setUp(self):
        self.kernels = Kernels3D()

    def column(self, nz):
        params = SimParams3D(nx=3, ny=2, nz=nz, dx=1.0, dy=1.0, dt=0.002)
        return params, SimState3D.create(nx=params.nx, ny=params.ny, nz=params.nz)

    def profiles(self, state, u, v, omega):
        return state.replace(
            u=jnp.broadcast_to(jnp.asarray(u)[:, None, None], state.u.shape),
            v=jnp.broadcast_to(jnp.asarray(v)[:, None, None], state.v.shape),
            omega=jnp.broadcast_to(jnp.asarray(omega)[:, None, None], state.omega.shape),
        )

    def test_depth_uniform_flow_has_no_vertical_advection(self):
        params, state = self.column(nz=3)
        state = self.profiles(state, [2.0] * 3, [-1.0] * 3, [0.0, 0.25, -0.5, 0.0])
        for tendency in self.kernels.vertical_advection(state, params):
            np.testing.assert_array_equal(tendency, 0.0)

    def test_quadratic_profile_for_upward_and_downward_flow(self):
        params, state = self.column(nz=3)
        centers = -(np.arange(params.nz) + 0.5) / params.nz
        for omega in (0.25, -0.25):
            with self.subTest(omega=omega):
                sample = self.profiles(
                    state, centers**2, centers - centers**2, [0.0, omega, omega, 0.0]
                )
                omega_centers = omega * np.array([0.5, 1.0, 0.5])
                exact = (-omega_centers * 2 * centers, -omega_centers * (1 - 2 * centers))
                tendencies = self.kernels.vertical_advection(sample, params)
                for actual, expected in zip(tendencies, exact):
                    expected_field = np.broadcast_to(
                        expected[:, None, None], actual.shape
                    )
                    np.testing.assert_allclose(actual, expected_field, atol=1e-7)

    def test_continuity_omega_is_positive_toward_surface(self):
        params, state = self.column(nz=3)
        # At constant depth, the upper layer diverges and the bottom layer
        # converges at the same rate. Continuity requires upward transport.
        u_x = jnp.array([0.125, 0.0, -0.125])[:, None, None]
        u = jnp.broadcast_to(u_x * (jnp.arange(params.nx + 1) * params.dx), state.u.shape)
        diagnosed = self.kernels.compute_omega(state.replace(u=u), params)
        expected = np.array([0.0, 0.125 / 3, 0.125 / 3, 0.0])[:, None, None]
        np.testing.assert_allclose(
            diagnosed.omega, np.broadcast_to(expected, state.omega.shape), atol=1e-7
        )

    def test_manufactured_tendency_converges_at_second_order(self):
        errors = []
        for nz in (16, 32, 64):
            params, state = self.column(nz)
            centers = -(np.arange(nz) + 0.5) / nz
            interfaces = -np.arange(nz + 1) / nz
            omega = np.sin(2 * np.pi * interfaces)
            omega[[0, -1]] = 0.0
            u = np.exp(centers)
            v = centers + centers**3
            actual = self.kernels.vertical_advection(
                self.profiles(state, u, v, omega), params
            )
            omega_centers = np.sin(2 * np.pi * centers)
            exact = -omega_centers * np.array([u, 1 + 3 * centers**2])
            residual = np.asarray([q[:, 0, 0] for q in actual]) - exact
            errors.append(np.sqrt(np.mean(residual**2, axis=1)))

        orders = np.log2(np.asarray(errors[:-1]) / np.asarray(errors[1:]))
        self.assertTrue(np.all((orders > 1.8) & (orders < 2.2)), orders)


if __name__ == "__main__":
    unittest.main()
