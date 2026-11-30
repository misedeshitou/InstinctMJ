"""Distance of points to the collision surface of the nine contact links (``track_contact_target`` with ``target="surface"``).

The collision primitives of every contact link are its exact capsules / spheres in the link frame (``body_spheres.segments``, the set ``sdf_contact``
uses; mesh geoms of the G1 full model are covered by fitted spheres). The distance of a point x to link b is
``max(0, min_i |x_l - closest point of segment i| - r_i)`` with ``x_l`` the point in the link frame: 0 when the surface of the link touches the point,
so a labelled terrain contact point is a reachable target (the link ORIGIN is 8-20 cm away from it). Differentiable w.r.t. the link pose.
"""

from __future__ import annotations

import numpy as np
import torch

from . import body_spheres

_CACHE: dict = {}


class LinkSurface:
    def __init__(self, profile, device, simplified: bool = True):
        segs = body_spheres.segments(simplified, links=profile.contact_links, profile=profile)
        t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32).reshape(-1, *np.shape(a)[1:]), device=device)  # noqa: E731
        self.A = [t(segs[k][0]) for k in profile.contact_links]  # per link (S_b, 3), link frame
        self.B = [t(segs[k][1]) for k in profile.contact_links]
        self.r = [t(segs[k][2]) for k in profile.contact_links]  # (S_b,)

    def distance_local(self, x_local: torch.Tensor) -> torch.Tensor:
        """(N, 9) distance [m] of the points ``x_local`` (N, 9, 3), point b in the frame of link b, to the surface of link b; 0 inside."""
        out = []
        for b in range(len(self.A)):
            A, AB, r = self.A[b], self.B[b] - self.A[b], self.r[b]
            q = x_local[:, b, None, :] - A  # (N, S_b, 3)
            s = ((q * AB).sum(-1) / (AB * AB).sum(-1).clamp(min=1e-12)).clamp(0.0, 1.0)  # (a sphere: AB = 0 -> s = 0)
            d = ((q - s.unsqueeze(-1) * AB).square().sum(-1) + 1e-12).sqrt() - r
            out.append(d.min(-1).values)
        return torch.relu(torch.stack(out, -1))


def link_surface(profile, device, simplified: bool = True) -> LinkSurface:
    key = (profile.name, str(device), bool(simplified))
    if key not in _CACHE:
        _CACHE[key] = LinkSurface(profile, device, simplified)
    return _CACHE[key]
