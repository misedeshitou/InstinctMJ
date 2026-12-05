# ACP RoboParty RP1 (24 DoF)

The 24-DoF configuration of RoboParty's RP1 from [Roboparty/rp1_description](https://github.com/Roboparty/rp1_description) at commit
`8c12d13ae05143bc1f67f51f1046ddb14cc9d112` (the commit PartyMimic pins): `robot_24dof.xml` (from `mjcf/`) and the 29 mesh files it
references (`meshes/`).

**Not part of the repository.** `rp1_description` gives no license, so the files are fetched, not redistributed (the repository is public).
They are kept **once per machine** in `~/rp1_resources/acp_rp1/` (`robot_24dof.xml`, `meshes/`, incl. the DH116S hand meshes
`meshes/dh116s_<side>/`) and every worktree reads that copy, so a new worktree needs nothing:

```bash
python -m instinct_mj.scripts.acp.fetch_rp1_description   # once per machine; honours HTTPS_PROXY
```

Where the model is read from (`instinct_mj.assets.acp_rp1.ACP_RP1_MODEL_DIR`): `$ACP_RP1_MODEL_DIR` when set, else this directory when it
holds its own `robot_24dof.xml` (the old per-worktree layout, still ignored by git), else `~/rp1_resources/acp_rp1/`. `fleet/deploy.sh`
copies `~/rp1_resources` to a new server with the code. In this directory the repository keeps this README and the generated hands
`dh116s_left.xml` / `dh116s_right.xml` (`scripts/acp/build_rp1_dh116s.py`).

* base_link-rooted free joint (`base_link_freejoint`), 24 hinge joints: legs 12, waist roll / yaw (no waist pitch), arms 5 x 2. The single
  wrist joint (`*_wrist_joint`) is the wrist roll of the 28-DoF model (same axis and range); the 28-DoF wrist yaw / pitch do not exist here.
* collision: capsules only (41), 7 per foot on `*_ankle_roll_link`, geom group 3; the visual meshes are group 2. The root `base_link` has
  no collision geom in the file.
* joint `armature`, `frictionloss` (0.1), `damping` (0.01), ranges and the motor `ctrlrange` are defined per joint in the file.
* mass 39.1 kg.

`instinct_mj.assets.acp_rp1.get_acp_rp1_spec()` loads the file and strips, at load time only: the `<sensor>` elements and the 24 `<motor>`
actuators (mjlab adds its position actuators with the task's gains). It adds one analytic capsule to `base_link` (the pelvis contact body,
see `acp_rp1.PELVIS_CAPSULE`).
