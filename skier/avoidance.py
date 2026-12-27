"""Local receding-horizon steering on a one-metre grid. No destination input."""

import numpy as np
from scipy.ndimage import distance_transform_edt


class Planner:
    def __init__(self, ground, mask):
        self.z = ground.z
        if ground.cell != 1 or mask.shape != self.z.shape:
            raise ValueError("Expected matching metre grids")
        self.mask = mask
        self.clear = distance_transform_edt(np.pad(mask < 2, 1))[1:-1, 1:-1]
        self.south, self.east = np.gradient(self.z)
        self.k, self.brake = [
            v.ravel()
            for v in np.meshgrid(
                np.linspace(-0.14, 0.14, 29), [0, 0.15, 0.3, 0.5, 0.75, 1.0]
            )
        ]
        self.previous = 0.0

    def __call__(self, col, row, vx, vy, speed, p):
        # Approximate plan-view candidates. MuJoCo executes only the first 0.2 s.
        angle = np.full_like(self.k, np.arctan2(vy, vx))
        x, y = np.full_like(angle, col), np.full_like(angle, row)
        v = np.full_like(angle, speed)
        cost = 60 * (self.k - self.previous) ** 2 + 25 * self.k**2
        dt = 0.1
        for j in range(30):
            i = x.astype(int).clip(0, self.z.shape[1] - 1)
            r = y.astype(int).clip(0, self.z.shape[0] - 1)
            dx, dy = self.east[r, i], -self.south[r, i]
            c, s = np.cos(angle), np.sin(angle)
            grade = dx * c + dy * s
            norm = 9.81 / np.sqrt(1 + dx * dx + dy * dy)
            along = -9.81 * grade / np.sqrt(1 + grade**2)
            across = norm * (dx * s - dy * c)
            # Hold the candidate, then coast toward the speed target.
            brake = self.brake if j < 12 else np.clip((v - 12) * 0.18, 0, 0.8)
            grip = norm * p.grip
            limit = grip * np.sqrt(1 - brake**2)
            desired = v * v * self.k if j < 12 else 0.0
            lat = across + np.clip(desired - across, -limit, limit)
            drag = 0.5 * p.rho * p.cda * v * v / p.mass
            v = np.maximum(0, v + dt * (along - drag - p.glide * norm - brake * grip))
            angle += dt * lat / np.maximum(v, 2)
            step = dt * v / np.sqrt(1 + grade**2)
            x += step * np.cos(angle)
            y -= step * np.sin(angle)
            i = x.astype(int).clip(0, self.z.shape[1] - 1)
            r = y.astype(int).clip(0, self.z.shape[0] - 1)
            space = self.clear[r, i]
            # Near hazards dominate. Open ground off trail remains a possible escape.
            cost += dt * (
                1200 * (space <= 1.5)
                + 8 * np.maximum(0, 5 - space) ** 2
                + 0.09 * np.maximum(0, 12 - space) ** 2
                + 3 * (self.mask[r, i] == 0)
                + 0.32 * (v - 12) ** 2
            )
        cost += 0.8 * (self.z[r, i] - self.z[int(row), int(col)])
        best = cost.argmin()
        self.previous = self.k[best]
        return self.previous, self.brake[best]
