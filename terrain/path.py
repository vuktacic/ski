"""Named cameras and the flyover path, in the local frame (metres)."""

import numpy as np
from scipy.interpolate import CubicSpline

FPS = 24
FRAMES = "flyover-720p"  # render folder: change it with the settings so old frames never mix in
# (position, target, focal length in mm on a 36 mm sensor)
VIEWS = {
    "overview": ((-1900, -2300, 2050), (250, 500, 1050), 28),
    "bowl": ((-500, -2300, 1500), (100, 300, 1020), 30),
    "strachan": ((-900, -500, 1330), (450, 1250, 1330), 35),
}
# seconds, position, target
KEYS = [
    (0, (-1900, -2350, 2050), (250, 400, 1050)),
    (5, (-1080, -1880, 1660), (150, 450, 1040)),
    (10, (-380, -1080, 1390), (250, 850, 1120)),
    (14, (130, -300, 1370), (480, 1250, 1290)),
    (20, (1180, 230, 1610), (330, 1230, 1260)),
]


def flyover():
    t = np.array([k[0] for k in KEYS], float)
    position = CubicSpline(t, np.array([k[1] for k in KEYS], float), bc_type="natural")
    target = CubicSpline(t, np.array([k[2] for k in KEYS], float), bc_type="natural")
    s = np.arange(int(t[-1] * FPS) + 1) / FPS
    return [(tuple(p), tuple(q), 30.0) for p, q in zip(position(s), target(s))]
