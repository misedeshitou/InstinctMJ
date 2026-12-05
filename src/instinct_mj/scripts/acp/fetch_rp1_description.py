"""Fetch the RP1 24-DoF model into ``ACP_RP1_MODEL_DIR`` (``assets/acp_rp1.py``: ``~/rp1_resources/acp_rp1`` unless the worktree has its own
copy or ``$ACP_RP1_MODEL_DIR`` is set; see ``assets/resources/acp_rp1/README.md``): ``robot_24dof.xml`` and the meshes it references, from the
pinned commit of Roboparty/rp1_description. The files are not redistributed with the repository (``rp1_description`` gives no license).
Once per machine: every worktree reads the same copy.

    python -m instinct_mj.scripts.acp.fetch_rp1_description [--force]

The download honours ``HTTPS_PROXY`` (urllib)."""

from __future__ import annotations

import argparse
import io
import re
import tarfile
import urllib.request

from instinct_mj.assets.acp_rp1 import ACP_RP1_MODEL_DIR, ACP_RP1_XML

COMMIT = "8c12d13ae05143bc1f67f51f1046ddb14cc9d112"
URL = f"https://codeload.github.com/Roboparty/rp1_description/tar.gz/{COMMIT}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="download again although the model is present")
    args = parser.parse_args()
    if not args.force and _present():
        print(f"[fetch_rp1_description] {ACP_RP1_XML} and its meshes are present (--force to download again)")
        return
    print(f"[fetch_rp1_description] downloading {URL}", flush=True)
    with urllib.request.urlopen(URL, timeout=600) as response:
        archive = tarfile.open(fileobj=io.BytesIO(response.read()), mode="r:gz")
    root = f"rp1_description-{COMMIT}"
    xml = archive.extractfile(f"{root}/mjcf/robot_24dof.xml").read()
    (ACP_RP1_MODEL_DIR / "meshes").mkdir(parents=True, exist_ok=True)
    meshes = _mesh_files(xml.decode())
    for name in meshes:
        (ACP_RP1_MODEL_DIR / "meshes" / name).write_bytes(archive.extractfile(f"{root}/meshes/{name}").read())
    ACP_RP1_XML.write_bytes(xml)
    print(f"[fetch_rp1_description] wrote {ACP_RP1_XML} and {len(meshes)} meshes")


def _mesh_files(xml: str) -> list[str]:
    return sorted(set(re.findall(r'file="meshes/([^"]+)"', xml)))


def _present() -> bool:
    return ACP_RP1_XML.is_file() and all((ACP_RP1_MODEL_DIR / "meshes" / n).is_file() for n in _mesh_files(ACP_RP1_XML.read_text()))


if __name__ == "__main__":
    main()
