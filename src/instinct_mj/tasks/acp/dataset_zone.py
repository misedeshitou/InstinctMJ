"""Refuse to train on dataset drafts and retired versions.

The dataset layout (2026-12-07, ``docs/datasets/README.md``): ``<project>/parts|sets/...`` hold published versions,
``<project>/_drafts/...`` versions still under review and ``<project>/_archive/...`` retired ones. A training run reads
only published versions; debug / eval runs (and evaluating an old checkpoint on its old data) set
``ACP_ALLOW_DRAFT=1`` (``fleet/launch.sh`` does this for ``--mode debug`` and ``--mode eval``).
"""

import os

GUARDED_ZONES = ("_drafts", "_archive")


def check_dataset_zone(path: str) -> str:
    """Return ``path``; raise if it resolves (symlinks followed) into a draft or archive zone and
    ``ACP_ALLOW_DRAFT`` is not ``1``."""
    real = os.path.realpath(os.path.expanduser(path))
    zone = next((z for z in GUARDED_ZONES if f"/{z}/" in real.replace(os.sep, "/") + "/"), None)
    if zone is not None and os.environ.get("ACP_ALLOW_DRAFT") != "1":
        raise RuntimeError(
            f"motion dataset {path} resolves to {real}, which is under {zone}/ (not a published version). "
            "Publish it first, or set ACP_ALLOW_DRAFT=1 for a debug / eval run."
        )
    return path
