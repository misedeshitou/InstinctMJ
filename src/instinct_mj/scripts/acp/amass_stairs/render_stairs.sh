#!/bin/bash
# [DS=rp1_open O=<out>] render_stairs.sh <GPU> <clip filters...>: $DS clips (default rp1_stairs) -> /data/miku/runs/instinctmj/retarget/stairs_amass/videos_stairs (offline rendering, AGENTS.md)
set -eo pipefail
G=$1; shift
W=/data/miku/datasets/instinctmj/acp_rp1_work/amass_stairs_oldcsv; DS=${DS:-rp1_stairs}; O=${O:-/data/miku/runs/instinctmj/retarget/stairs_amass/videos_stairs}
source ~/envs/instinct_mj/bin/activate
export PYTHONPATH=$HOME/InstinctMJ-scan-soft/src CUDA_VISIBLE_DEVICES=$G MUJOCO_GL=egl
E=$(python - <<PY
import ctypes
from mujoco.egl import egl_ext
from OpenGL import EGL
q = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_long))(ctypes.cast(EGL.eglGetProcAddress(b"eglQueryDeviceAttribEXT"), ctypes.c_void_p).value)
for i, d in enumerate(egl_ext.eglQueryDevicesEXT()):
    v = ctypes.c_long(-1)
    if q(ctypes.cast(d, ctypes.c_void_p).value, 0x323A, ctypes.byref(v)) and v.value == 0:
        print(i); break
PY
)
[ -n "$E" ] || { echo "no EGL device for GPU $G"; exit 1; }
export MUJOCO_EGL_DEVICE_ID=$E
echo "GPU $G -> EGL $E"
python $(dirname $(readlink -f $0))/${R:-render_stairs.py} $W/$DS $O $W/reports/stairs_build.json "$@" 2>&1 | grep -v -i warp
echo RENDER_DONE
