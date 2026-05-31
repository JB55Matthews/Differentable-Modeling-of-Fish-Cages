from functools import partial

import jax

from sim_params import SimParams
from sim_state import SimState
from kernels_2d import kernels_2d

class Solver:
    def __init__(self, params: SimParams):
        self.params = params
        self.kernels = kernels_2d()

    @partial(jax.jit, static_argnums=0)
    def step(self, state: SimState) -> SimState:
        s1 = self.kernels.update_wet_dry(state, self.params)
        s2 = self.kernels.update_continuity(s1, self.params)
        return self.kernels.predict_momentum(s2, self.params)
