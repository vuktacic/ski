"""Capture every physics step, seven model rays and the controller's projected arc."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import interp1d

from terrain.surface import Terrain

from .descent import (
    CHECKPOINT,
    DURATION,
    OPTIONS,
    Policy,
    Site,
    launches,
    network,
    simulate,
)


def capture(path):
    torch.set_num_threads(1)
    run = json.loads(path.read_text())
    ref = np.array(run["frames"])
    model = network().eval()
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
    site = Site()
    g = Terrain(site.g.z[50:-50, 50:-50], site.g.west + 50, site.g.north - 50)
    p = Policy(site, g, model, run["seed"], **OPTIONS["combined"])
    p.trace = {"rays": [], "projection": []}
    f, _ = simulate(
        g,
        dict(launches())[run["launch"]],
        p,
        duration=DURATION,
        keep_stops=True,
        dense=True,
    )
    np.testing.assert_array_equal(f[::25, :17], ref)
    assert p.interventions == run["guard_ticks"]
    t = np.arange(round((f[-1, 0] + 0.002) * 60)) / 60
    poses = interp1d(f[:, 0], f[:, :17], axis=0)(t)
    poses[:, 0] = t
    folder = path.with_suffix("")
    folder.mkdir(exist_ok=True)
    np.savez(folder / "film.npz", poses=poses, overrides=p.interventions, **p.trace)
    print(len(f), len(poses), len(p.trace["rays"]), len(p.trace["projection"]))


if __name__ == "__main__":
    capture(Path(sys.argv[1]))
