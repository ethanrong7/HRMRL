"""Verified offline episodes and donor menus for the first-hit comparisons."""
import csv
import hashlib
from pathlib import Path

import numpy as np


SELECTOR_SHA = "9941752a41572db2811a865d32be794e51e0aca513950ca656a0f0a81dc1f775"
MENUS_SHA = "4c058c32aa4f0b6f624a97dc804710b34f9369342770b545b55c3efae372d8bf"
SEED = 1963122414
# The order fixes the second component of each NumPy seed. Each pair gives
# SHA-256 for the training NPZ, then the complete episode permutation (<i8).
ARCHIVES = {
    "pointmaze-giant-navigate-v0": (
        "1f9ccbee4632cf6c8e346c669de65d8b1e93e7cafdc24056a0d5bee5b0e24895",
        "6d6294a402d6842bbc94baf4dcc9c4a4f4745ae214abaf3dc892fc3ea9caf542"),
    "pointmaze-giant-stitch-v0": (
        "73cb5b24aad0328d1895f6ff1cc87d44cf4691917cacfec4c574a605538a79da",
        "beccc4e65f06d57c46f26922d9f7b1cfdd06231cb84ce584b886c7fc33fa8b0c"),
    "pointmaze-large-stitch-v0": (
        "9add335e598e48ebc483447d61415a9755ffb738ddfc406cb9708b2a238992e8",
        "ab349941156583b0f8692b1967bbb60635caaa9ee4743498c3b58f6fd233e16c"),
    "antmaze-giant-navigate-v0": (
        "387791c414cfba2d77eda64a47f3b6db7950bdf146ae901e4f08c2c2f9e0f3aa",
        "1b9dff66b8ff597f17bb01d66ade4ab0eaa66231e3d68764a33a18f13f1929c6"),
    "antmaze-large-stitch-v0": (
        "f688759187a2d193760eab70a66ec4f16aa5b20f953ebb63b1f1f4e8a5743cbf",
        "436d80429eac250d9f7bd7189a9644d0cb96edf74547053a78bf46ad16a11f8a"),
}


def verify(path, digest):
    with Path(path).open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected SHA-256 for {path}")


def menus(root):
    path = root / "offline" / "menus.csv"
    verify(path, MENUS_SHA)
    by_dataset = {ds: [] for ds in ARCHIVES}
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            by_dataset[row["case"]].append(row)
    return by_dataset


def read(data_dirs, ds):
    name = ds + ".npz"
    path = next((p / name for p in data_dirs if (p / name).is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Missing {name} in --data-dir")
    verify(path, ARCHIVES[ds][0])
    with np.load(path, allow_pickle=False) as z:
        xy = z["observations"][:, :2].copy()
        terminals = z["terminals"].reshape(-1)
    if (xy.shape != (len(terminals), 2) or not np.isfinite(xy).all()
            or not terminals[-1] or not np.isin(terminals, [0, 1]).all()):
        raise ValueError(f"Invalid training trajectories for {ds}")
    return xy, terminals


def split(ds, xy, terminals, rows):
    """Reconstruct training and query subsets and verify donor membership."""
    ends = np.flatnonzero(terminals)
    starts = np.r_[0, ends[:-1] + 1]
    rng = np.random.default_rng([SEED, list(ARCHIVES).index(ds)])
    perm = rng.permutation(len(ends))
    if hashlib.sha256(perm.astype("<i8").tobytes()).hexdigest() != ARCHIVES[ds][1]:
        raise ValueError(f"Episode permutation mismatch for {ds}")
    fit, queries, donors = map(np.sort, np.split(perm, [7 * len(ends) // 10, 8 * len(ends) // 10]))
    episodes = np.repeat(np.arange(len(ends)), ends - starts + 1)
    chosen = []
    for k in queries:
        ix = np.arange(starts[k], ends[k] + 1 - 150)
        eligible = ix[np.linalg.norm(xy[ix + 150] - xy[ix], axis=1) >= 3]
        count = min(len(eligible), 500 // len(queries))
        chosen.extend(rng.choice(eligible, size=count, replace=False).tolist())
    if chosen != [int(r["start"]) for r in rows]:
        raise ValueError(f"Query mismatch for {ds}")
    donor_mask = np.isin(np.arange(len(ends)), donors)
    for r in rows:
        i = int(r["start"])
        ids = np.fromstring(r["candidates"], sep=" ", dtype=np.int64)
        ep = episodes[ids]
        if (episodes[i] != int(r["episode"]) or len(ids) != int(r["n"])
                or len(np.unique(ep)) != len(ids) or len(ids) > 16
                or not donor_mask[ep].all() or (ids + 150 > ends[ep]).any()
                or ((ids - starts[ep]) % 5).any()):
            raise ValueError(f"Invalid donor menu for {ds} row {i}")
    mask = np.isin(episodes, fit)
    return xy[mask], terminals[mask]


def outcomes(ds, xy, row, ids):
    """Recompute the archived first-hit indices, including the handoff frame."""
    i = int(row["start"])
    paths = xy[ids[:, None] + 50 + np.arange(101)]

    def first(target, radius, field):
        hit = np.linalg.norm(paths - target, axis=2) <= radius
        steps = np.where(hit.any(axis=1), hit.argmax(axis=1), 101)
        if not np.array_equal(steps, np.fromstring(row[field], sep=" ", dtype=np.int64)):
            raise ValueError(f"{field} mismatch for {ds} row {i}")
        return steps

    g = first(xy[i + 150], 1.0 if ds.startswith("point") else 0.5, "first_goal")
    b = first(xy[i], 0.75, "first_return")
    return g, b
