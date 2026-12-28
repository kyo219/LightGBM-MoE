"""Independent rows drawn from populations that differ in mean, in noise, in both or in neither."""

import numpy as np
from scipy.special import ndtr

# Populations are visible through the inputs unless noted.
#   mean, scale, both  one threshold on x0. Only the named law differs.
#   xor, oblique, ring  the same two laws behind a harder border.
#   masked  xor under a strong shared wave. shared: a weaker contrast on a rich shared trunk.
#   nested  three populations, one of them split again on another input.
#   waves  opposite nonlinear responses with no linear contrast between the populations.
# Controls without populations that a gate could use.
#   latent  the state is an independent coin, so no input identifies it.
#   uniform  one mean and one noise level. smooth: one mean, noise varying smoothly.
POPULATIONS = ("mean", "scale", "both", "xor", "oblique", "ring", "masked", "shared", "nested", "waves")
CONTROLS = ("latent", "uniform", "smooth")
NAMES = POPULATIONS + CONTROLS


def sample(name, seed, rows=6000):
    """Return inputs, targets, the four disjoint blocks, states (or None) and the true mean."""
    rng = np.random.default_rng([sum(map(ord, name)), seed])
    x = rng.normal(size=(rows, 6))
    e = rng.normal(size=rows)
    a, b, c, d, f, g = x.T
    state = (a > 0).astype(int)
    if name in ("xor", "masked"):
        state = ((a > 0) != (c > 0)).astype(int)
    elif name == "oblique":
        state = (a + c > 0).astype(int)
    elif name == "ring":
        state = (a**2 + c**2 > 2 * np.log(2)).astype(int)
    elif name == "nested":
        state = np.where(a > 0, 1 + (c > 0), 0)
    elif name == "latent":
        state = (rng.random(rows) < 0.5).astype(int)
    trunk = d + np.sin(2 * f)
    slope = np.array([2.0, -2.0, 0.0])[state] * b
    sd = np.array([0.4, 1.0, 0.7])[state]
    if name == "mean":
        sd = 0.6
    elif name == "scale":
        slope, sd = 2.0 * b, np.array([0.3, 1.2])[state]
    elif name == "masked":
        trunk = trunk + 6 * np.sin(2 * g)
    elif name == "shared":
        trunk = trunk + 3 * np.sin(2 * g) + 2 * np.abs(d) + 2 * (b > 0.5) * f
        slope = slope / 2
    elif name == "waves":
        slope = np.where(state, 2.0, -2.0) * np.cos(2 * b)
    elif name in ("uniform", "smooth"):
        slope = 2.0 * b
        sd = 0.6 if name == "uniform" else 0.3 + 0.9 * ndtr(1.5 * a)
        state = None
    mean = trunk + slope
    parts = np.split(np.arange(rows), np.array([15, 19, 24]) * rows // 30)
    issued = trunk if name == "latent" else mean
    return x, mean + sd * e, parts, state, issued
