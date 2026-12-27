"""One MuJoCo body on a plane. SI units, x downhill and y skier's left."""

from dataclasses import dataclass
from math import cos, sin, radians, hypot, sqrt, isfinite


@dataclass(frozen=True)
class Plane:
    # Illustrative parameters for experiments, not fitted skier or snow data.
    slope_deg: float = 20
    mass: float = 70
    grip: float = 1.5
    glide: float = 0.04
    rho: float = 1.1
    cda: float = 0.4375  # Preserve CdA per kg from the 80 kg baseline.
    dt: float = 0.002

    def __post_init__(self):
        if not all(isfinite(v) for v in vars(self).values()) or not (
            0 <= self.slope_deg < 90
            and min(self.mass, self.dt) > 0
            and min(self.grip, self.glide, self.rho, self.cda) >= 0
        ):
            raise ValueError("Invalid plane parameters")

    @property
    def gravity(self):
        return 9.81 * sin(radians(self.slope_deg)), 9.81 * cos(radians(self.slope_deg))


@dataclass(frozen=True)
class Forces:
    x: float
    y: float
    lateral_request: float
    lateral: float
    brake: float
    snow: float
    drag: float


def forces(p, velocity, curvature, braking):
    """Return applied forces in N, excluding gravity. Positive curvature turns left."""
    vx, vy = velocity
    v = hypot(vx, vy)
    if not (0 <= braking <= 1 and isfinite(curvature) and isfinite(v)):
        raise ValueError("Expected finite inputs and braking in [0,1]")
    # From rest, gravity defines the incipient direction of travel.
    ux, uy = (vx / v, vy / v) if v else (1.0, 0.0)
    downhill, normal = p.gravity
    load = p.mass * normal
    limit = p.grip * load
    # Prevent dissipation alone from reversing the skier in one Euler step.
    available = max(0.0, p.mass * (v / p.dt + downhill * ux))
    drag = min(0.5 * p.rho * p.cda * v * v, available)
    snow = min(p.glide * load, available - drag)
    brake = min(braking * limit, max(0.0, available - drag - snow))
    # Braking has priority. Passive glide is separate from the edge budget.
    remaining = sqrt(max(0.0, limit**2 - brake**2))
    request = p.mass * (v * v * curvature + downhill * uy)
    lateral = max(-remaining, min(request, remaining))
    resist = drag + snow + brake
    return Forces(
        -ux * resist - uy * lateral,
        -uy * resist + ux * lateral,
        request,
        lateral,
        brake,
        snow,
        drag,
    )


class Skier:
    def __init__(self, plane=Plane(), velocity=(0.0, 0.0)):
        import mujoco

        self.mj = mujoco
        self.plane = plane
        gx, gn = plane.gravity
        # Rotate the world frame into the slope. Slide joints enforce the
        # surface constraint exactly, so no MuJoCo contact friction is added.
        self.model = mujoco.MjModel.from_xml_string(f"""
        <mujoco>
          <option timestep="{plane.dt}" gravity="{gx} 0 {-gn}" integrator="Euler"/>
          <worldbody><body>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <geom type="sphere" size="0.1" mass="{plane.mass}"/>
          </body></worldbody>
        </mujoco>""")
        self.data = mujoco.MjData(self.model)
        self.data.qvel[:] = velocity

    def step(self, curvature, braking=0.0):
        f = forces(self.plane, self.data.qvel, curvature, braking)
        self.data.qfrc_applied[:] = (f.x, f.y)
        self.mj.mj_step(self.model, self.data)
        return f


if __name__ == "__main__":
    for name, k, b in [
        ("traverse", 0, 0),
        ("uphill", 1 / 15, 0),
        ("downhill", -1 / 15, 0),
        ("braking downhill", -1 / 15, 0.8),
    ]:
        sim = Skier(velocity=(0, 15))
        f = sim.step(k, b)
        print(
            f"{name}: requested {f.lateral_request:.1f} N, applied {f.lateral:.1f} N, brake {f.brake:.1f} N"
        )
