"""Switches of the height-scan model "max per cell + structured noise + occlusion holes" (``logs/plans/scan_maxpool_noise_occlusion_12_12.md``,
2026-12-12), read from the environment of this process when the env config is built. All three default ON since 2026-12-12 (user; unset =
``max`` / ``struct`` / ``head`` with the default values below); ``0`` / ``off`` turns one off. All three off, every scan is bit-identical to the single
centre ray of before 2026-12-12 (the checkpoints before then were trained so: set all three to ``off`` to evaluate / resume them as trained).

* ``ACP_SCAN_POOL=max[:<k>[:<span>]]``: every cell of every scan (actor, planner, critic, the imagination's) casts k x k sub-rays over the central
  ``span`` x ``span`` square of the cell and keeps the highest hit (default k 3, span 0.067 m: 3.3 cm apart, a 4 cm rung is always hit).
* ``ACP_SCAN_NOISE=struct[:<z_sigma>,<tau>,<edge_p>,<drop_p>]``: structured noise of the actor / planner scans on top of the per-cell noise: a
  per-env frame z offset (sigma ``z_sigma`` m, time constant ``tau`` s), edge jitter (a cell whose 3 x 3 neighbourhood spans more than 0.1 m takes a
  random neighbour's value w.p. ``edge_p``) and random holes (w.p. ``drop_p``). Default 0.02, 0.5, 0.1, 0.02.
* ``ACP_SCAN_OCCLUSION=head[:<x>,<y>,<z>[,<range>]]``: occlusion holes of the actor / planner scans: a cell whose top point is not visible from a
  virtual sensor at (x, y, z) in the estimated pelvis yaw frame (or farther than ``range`` m) is a hole (default 0.05, 0, 0.5, 5.0: a head sensor).

Holes (occlusion and noise) take the highest visible neighbour when most of their 3 x 3 neighbourhood is visible, else the height under the pelvis.
The critic / world-model scans get the pooling only (privileged inputs stay noise free). The settings live in the sensor cfgs (``params/env.yaml``)
and in the runner checkpoints (``planb.config()["scan"]``)."""

from __future__ import annotations

import os

_OFF = ("", "0", "off", "false", "no", "none")

POOL_DEFAULT = (3, 0.067)
NOISE_DEFAULT = (0.02, 0.5, 0.1, 0.02)
OCCLUSION_DEFAULT = (0.05, 0.0, 0.5, 5.0)


DEFAULTS = {"ACP_SCAN_POOL": "max", "ACP_SCAN_NOISE": "struct", "ACP_SCAN_OCCLUSION": "head"}
"""The value of an unset variable (2026-12-12, user: all three on by default)."""


def _var(name: str) -> str:
    v = os.environ.get(name)
    return (DEFAULTS[name] if v is None else v).strip().lower()


def pool() -> tuple[int, float] | None:
    """``ACP_SCAN_POOL`` (default ``max``): (k, span) or None."""
    v = _var("ACP_SCAN_POOL")
    if v in _OFF:
        return None
    parts = v.split(":")
    if parts[0] != "max" or len(parts) > 3:
        raise ValueError(f"ACP_SCAN_POOL={v!r}: expected max[:<k>[:<span>]]")
    k = int(parts[1]) if len(parts) > 1 else POOL_DEFAULT[0]
    span = float(parts[2]) if len(parts) > 2 else POOL_DEFAULT[1]
    if k < 2 or span <= 0:
        raise ValueError(f"ACP_SCAN_POOL={v!r}: k >= 2 and span > 0")
    return k, span


def noise() -> tuple[float, float, float, float] | None:
    """``ACP_SCAN_NOISE`` (default ``struct``): (z_sigma, tau, edge_p, drop_p) or None."""
    v = _var("ACP_SCAN_NOISE")
    if v in _OFF:
        return None
    head, _, rest = v.partition(":")
    if head != "struct":
        raise ValueError(f"ACP_SCAN_NOISE={v!r}: expected struct[:<z_sigma>,<tau>,<edge_p>,<drop_p>]")
    vals = tuple(float(x) for x in rest.split(",")) if rest else NOISE_DEFAULT
    if len(vals) != 4 or vals[0] < 0 or vals[1] <= 0 or not (0 <= vals[2] <= 1 and 0 <= vals[3] <= 1):
        raise ValueError(f"ACP_SCAN_NOISE={v!r}: four values, z_sigma >= 0, tau > 0, probabilities in [0, 1]")
    return vals


def occlusion() -> tuple[float, float, float, float] | None:
    """``ACP_SCAN_OCCLUSION`` (default ``head``): (x, y, z, range) of the virtual sensor or None."""
    v = _var("ACP_SCAN_OCCLUSION")
    if v in _OFF:
        return None
    head, _, rest = v.partition(":")
    if head != "head":
        raise ValueError(f"ACP_SCAN_OCCLUSION={v!r}: expected head[:<x>,<y>,<z>[,<range>]]")
    if not rest:
        return OCCLUSION_DEFAULT
    vals = [float(x) for x in rest.split(",")]
    if len(vals) == 3:
        vals.append(OCCLUSION_DEFAULT[3])
    if len(vals) != 4 or vals[3] <= 0:
        raise ValueError(f"ACP_SCAN_OCCLUSION={v!r}: x,y,z[,range > 0]")
    return tuple(vals)


def sensor_kwargs(actor: bool) -> dict:
    """Fields of ``PelvisRayCastSensorCfg`` for a scan: the pooling on every scan, noise and occlusion on the actor / planner scans only."""
    kw = {}
    p = pool()
    if p is not None:
        kw.update(sub_rays=p[0], sub_span=p[1])
    if actor:
        n, o = noise(), occlusion()
        if n is not None:
            kw["struct_noise"] = n
        if o is not None:
            kw.update(occlusion_origin=o[:3], occlusion_range=o[3])
    return kw


def config() -> dict:
    """The scan switches of this process (lists, numbers, None): recorded with the plan-B switches in the checkpoints."""
    p, n, o = pool(), noise(), occlusion()
    return {"pool": None if p is None else list(p), "noise": None if n is None else list(n), "occlusion": None if o is None else list(o)}


OFF_CONFIG = {"pool": None, "noise": None, "occlusion": None}
"""The scan of every recording made before 2026-12-12."""


def check(recorded: dict | None, what: str) -> None:
    """Warn if ``what`` was trained with other scan switches than this process (the input shapes are the same: it would load silently)."""
    rec, cur = OFF_CONFIG if recorded is None else recorded, config()
    diff = {k: (rec.get(k), cur[k]) for k in cur if rec.get(k) != cur[k]}
    if diff:
        print(f"[scan] WARNING {what}: trained with other scan switches (ACP_SCAN_POOL / ACP_SCAN_NOISE / ACP_SCAN_OCCLUSION), (recorded, now): {diff}",
              flush=True)


def summary() -> str:
    c = config()
    return f"[scan] pool={c['pool']} noise={c['noise']} occlusion={c['occlusion']}"
