"""A only. Give the controller future GPS as a diagnostic, never as policy input."""

import json

import numpy as np

from .closed_loop import DEST, commands, open_slope
from .skis import simulate


def diagnostic(gps, seed):
    ground = open_slope()

    def oracle(col, row, vx, vy, speed, p):
        nonlocal tick
        t = tick / 5 + 2
        tick += 1
        target = np.array([np.interp(t, np.arange(11), axis) for axis in gps.T])
        pos = np.array([ground.west + col, ground.north - row])
        return commands(target - pos, np.array([vx, vy]), speed, p)

    tick = 0
    f, _ = simulate(ground, [0, 0, 0, *seed[-1]], oracle, duration=8)
    return f[::20, 1:3]


def main():
    data = json.loads((DEST / "runs.json").read_text())
    results = {}
    for n, r in data.items():
        gps = np.array(r["gps"])
        paths = {
            "oracle": diagnostic(gps, r["seed"]),
            "closed": np.array(r["frames"])[:161:20, 1:3],
        }
        results[n] = {}
        for name, path in paths.items():
            error = np.linalg.norm(path[1:] - gps[1:9], axis=1)
            print(n, name, error.round(2), error.mean())
            results[n][name] = {"path": path.tolist(), "errors": error.tolist()}
    (DEST / "diagnostic.json").write_text(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    main()
