"""Inverse dynamics on the local plane. All force terms are per unit mass."""

import numpy as np
from .plane import Plane


def longitudinal(uv, slope, dt, lateral_ratio, p=Plane()):
    """Use endpoint speed change and trapezoidal gravity/drag along the path."""
    uv = np.asarray(uv, dtype=float)
    vel = np.column_stack((uv, uv @ slope))
    speed = np.linalg.norm(vel, axis=1)
    if dt <= 0 or min(speed) <= 0:
        raise ValueError("Expected forward motion and increasing timestamps")
    normal = 9.81 / np.sqrt(1 + np.dot(slope, slope))
    downhill = -9.81 * np.mean(vel[:, 2] / speed)
    accel = (speed[1] - speed[0]) / dt
    total = downhill - accel
    glide = p.glide * normal
    drag = p.rho * p.cda / (2 * p.mass) * np.mean(speed**2)
    residual = total - glide - drag
    # Only the positive part can represent braking. Preserve signed errors too.
    return dict(
        normal=normal,
        speed_squared=np.mean(speed**2),
        downhill=downhill,
        accel=accel,
        total=total,
        glide=glide,
        drag=drag,
        residual=residual,
        combined=np.hypot(lateral_ratio, max(residual, 0) / normal),
    )
