"""Sun position over Cypress, and which golden hour reaches a given line."""

import datetime as dt

import numpy as np

LATITUDE, LONGITUDE = 49.396, -123.204


def position(when):
    """Azimuth from true north and elevation in degrees, for an aware datetime. Good to about 0.1 degree."""
    n = (when - dt.datetime(2000, 1, 1, 12, tzinfo=dt.timezone.utc)).total_seconds() / 86400
    mean, anomaly = np.radians(280.460 + 0.9856474 * n), np.radians(357.528 + 0.9856003 * n)
    ecliptic = mean + np.radians(1.915 * np.sin(anomaly) + 0.020 * np.sin(2 * anomaly))
    tilt = np.radians(23.439 - 4e-7 * n)
    right = np.arctan2(np.cos(tilt) * np.sin(ecliptic), np.cos(ecliptic))
    decline = np.arcsin(np.sin(tilt) * np.sin(ecliptic))
    hour = np.radians((18.697374558 + 24.06570982441908 * n) * 15 + LONGITUDE) - right
    lat = np.radians(LATITUDE)
    up = np.arcsin(np.sin(lat) * np.sin(decline) + np.cos(lat) * np.cos(decline) * np.cos(hour))
    az = np.arctan2(-np.sin(hour), np.tan(decline) * np.cos(lat) - np.sin(lat) * np.cos(hour))
    up = np.degrees(up)
    refraction = 0.0167 / np.tan(np.radians(up + 7.31 / (up + 4.4)))
    return float(np.degrees(az) % 360), float(up + refraction)


def direction(azimuth, elevation):
    a, e = np.radians([azimuth, elevation])
    return np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)])


def lit(height, points, toward, reach=9000.0):
    """Whether bare terrain leaves each point in sunlight. height(x, y) may return NaN."""
    s = np.geomspace(4, reach, 260)[:, None]
    q = points[None] + s[..., None] * toward + [0, 0, 1.0]
    ground = height(q[..., 0], q[..., 1])
    return ~(np.nan_to_num(ground, nan=-1e9) > q[..., 2]).any(0)
