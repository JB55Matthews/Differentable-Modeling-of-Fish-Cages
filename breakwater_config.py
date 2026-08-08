import jax.numpy as jnp


class BreakwaterConfig:
    """Application constants for the breakwater design example."""

    NX = 150
    NY = 60
    NZ = 5
    DX = 1.0
    DY = 1.0
    DT = 0.002
    G = 9.81
    H0 = 5.0

    BUILD_START_X = 50
    BUILD_END_X = 90
    FACILITY_X_START = 100
    FACILITY_X_END = 130
    FACILITY_Y_START = 20
    FACILITY_Y_END = 40

    MAX_HEIGHT = 3.0
    TARGET_VOLUME = 400.0


def build_zone(cfg=BreakwaterConfig):
    return jnp.zeros((cfg.NY, cfg.NX)).at[:, cfg.BUILD_START_X:cfg.BUILD_END_X].set(1.0)


def impact_mask(cfg=BreakwaterConfig):
    return jnp.zeros((cfg.NY, cfg.NX)).at[
        cfg.FACILITY_Y_START:cfg.FACILITY_Y_END,
        cfg.FACILITY_X_START:cfg.FACILITY_X_END,
    ].set(1.0)


BUILD_ZONE = build_zone()
IMPACT_MASK = impact_mask()
