"""For each hand pin, sign of (pin - rung axis) . (pelvis - rung axis) horizontally: >0 inner (ok), <0 outer (bad)."""
import sys
from pathlib import Path
import mujoco, numpy as np, yaml
from instinct_mj.assets.acp_rp1 import get_acp_rp1_spec
LIMBS = ["left_ankle_roll_link","right_ankle_roll_link","left_wrist_link","right_wrist_link"]
model=get_acp_rp1_spec().compile(); data=mujoco.MjData(model)
root=Path(sys.argv[1]); meta=yaml.safe_load(open(root/"metadata.yaml"))
for e in meta["motion_files"]:
    stem=Path(e["motion_file"]).stem
    mo=np.load(root/e["motion_file"]); tg=np.load(root/"motions"/f"{stem}.targets.npz")
    geoms=yaml.safe_load(open(root/meta["terrains"][e["terrain_id"]]["terrain_geoms"]))
    rungs=[]
    for g in geoms:
        if g["type"]=="cylinder":
            m9=np.zeros(9); mujoco.mju_quat2Mat(m9,np.array(g["quat"],float)); rungs.append((np.array(g["pos"]),m9.reshape(3,3)[:,2]))
    bp=mo["base_pos_w"]; pin=tg["pin"]; bad=0; tot=0
    for k in (2,3):
        prev=None
        for t in range(len(pin)):
            if np.isnan(pin[t,k,0]): prev=None; continue
            if prev is not None and np.linalg.norm(pin[t,k]-prev)<1e-4: continue
            prev=pin[t,k].copy(); tot+=1
            c,ax=min(rungs,key=lambda ca:np.linalg.norm((pin[t,k]-ca[0])-((pin[t,k]-ca[0])@ca[1])*ca[1]))
            v=pin[t,k]-c; v-=(v@ax)*ax; v[2]=0
            body=bp[t]-c; body-=(body@ax)*ax; body[2]=0
            if v@body<0: bad+=1
    print(f"{stem}: {tot} hand holds, {bad} on the OUTER side")
