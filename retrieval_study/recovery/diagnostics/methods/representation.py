"""Native goal coordinates and context for a movement, in OGBench observation units."""
import numpy as np


def represent(obs):
    x = np.asarray(obs)
    # State observations. Maze XY, or cube center XYZ, including the Scene cube.
    # The arm context removes planar translation, as in the M8 archive.
    if x.shape[-1] in (28, 40):
        p = x[..., 19:22]
        c = np.concatenate((p[..., 2:3], x[..., 17:18]/6, x[..., 12:15]-p,
                            x[..., 18:19]), axis=-1)
    elif x.shape[-1] in (2, 29, 69, 67):
        p = x[..., :2]
        c = p
    else:
        raise ValueError(f"unregistered state schema {x.shape}")
    return p, c


def write_position(goals, coords):
    out = np.copy(goals)
    if out.shape[-1] in (28, 40):
        out[..., 19:22] = coords
    else:
        out[..., :2] = coords
    return out
