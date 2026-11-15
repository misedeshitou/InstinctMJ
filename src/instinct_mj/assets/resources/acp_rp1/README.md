# ACP RoboParty RP1 (24 DoF)

The 24-DoF configuration of RoboParty's RP1 from [Roboparty/rp1_description](https://github.com/Roboparty/rp1_description) at commit
`8c12d13ae05143bc1f67f51f1046ddb14cc9d112` (the commit PartyMimic pins): `robot_24dof.xml` (from `mjcf/`) and the 29 mesh files it
references (`meshes/`).

**Not part of the repository.** `rp1_description` gives no license, so the files are fetched, not redistributed:

```bash
python -m instinct_mj.scripts.acp.fetch_rp1_description   # honours HTTPS_PROXY
```

* base_link-rooted free joint (`base_link_freejoint`), 24 hinge joints: legs 12, waist roll / yaw (no waist pitch), arms 5 x 2. The single
  wrist joint (`*_wrist_joint`) is the wrist roll of the 28-DoF model (same axis and range); the 28-DoF wrist yaw / pitch do not exist here.
* collision: capsules only (41), 7 per foot on `*_ankle_roll_link`, geom group 3; the visual meshes are group 2. The root `base_link` has
  no collision geom in the file.
* joint `armature`, `frictionloss` (0.1), `damping` (0.01), ranges and the motor `ctrlrange` are defined per joint in the file.
* mass 39.1 kg.

`instinct_mj.assets.acp_rp1.get_acp_rp1_spec()` loads the file and strips, at load time only: the `<sensor>` elements and the 24 `<motor>`
actuators (mjlab adds its position actuators with the task's gains). It adds one analytic capsule to `base_link` (the pelvis contact body,
see `acp_rp1.PELVIS_CAPSULE`).
