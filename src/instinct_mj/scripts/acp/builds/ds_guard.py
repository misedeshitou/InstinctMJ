"""Guard for one-off dataset build scripts (AGENTS.md "数据集版本", 2026-12-07).

A build script turns one parent version into one new draft. It calls ``begin`` first and ``end`` last:

    python -m instinct_mj.scripts.acp.builds.ds_guard begin --parent sets/rp1_main/v25 --target sets/rp1_main/v26 --script "$0" -- "$@"
    ...  # write only into the target: ~/Datasets/_drafts/sets/rp1_main/v26
    python -m instinct_mj.scripts.acp.builds.ds_guard end --target sets/rp1_main/v26

``begin`` refuses when
  - the target is not under ``_drafts/`` (so a build never writes into a published or retired version),
  - the target already has ``_build/DONE`` (the same fix would run twice, e.g. deepening pits twice),
  - the target exists and its ``VERSION.md`` names another parent (a v24 fix run on v25),
  - the parent does not exist.
It writes ``_build/BUILD.md`` (command line, git commit of the script, parent path and the sha256 of its metadata.yaml,
host, date) and a frozen, non-executable copy of the script in ``_build/scripts/``. ``end`` writes ``_build/DONE``.
A new target (not made by ``mds new``) is created with a ``VERSION.md`` naming the parent.
From python: ``begin(parent, target, script, argv)`` / ``end(target)``.
"""

import argparse
import datetime
import hashlib
import os
import re
import shutil
import socket
import stat
import subprocess
import sys

ROOT = os.environ.get("DS_GUARD_ROOT", "/data/miku/datasets")
ZONES = ("", "_archive/", "_drafts/")


class GuardError(RuntimeError):
    pass


def _root(project: str) -> str:
    return os.path.join(ROOT, project)


def _vid(v: str) -> str:
    if not re.fullmatch(r"(parts/[a-z0-9_]+/[a-z0-9_]+|sets/[a-z0-9_]+)/v\d+", v):
        raise GuardError(f"bad version id {v!r}: parts/<robot>/<terrain>/vN or sets/<robot>_<use>/vN")
    return v


def _find(project: str, vid: str):
    for z in ZONES:
        p = os.path.join(_root(project), z + vid)
        if os.path.isdir(p):
            return z, p
    return None, None


def _git_commit(path: str) -> str:
    try:
        d = os.path.dirname(os.path.realpath(path))
        c = subprocess.run(["git", "-C", d, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", d, "status", "--porcelain", "--", os.path.realpath(path)], capture_output=True, text=True).stdout.strip()
        return c + (" (script has uncommitted changes)" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown (not in a git checkout)"


def begin(parent: str, target: str, script: str, argv=(), project: str = "instinctmj") -> str:
    """Check, create the target if needed, write _build/BUILD.md; return the absolute target dir."""
    target = _vid(target)
    pz, ppath = _find(project, _vid(parent))
    if ppath is None:
        raise GuardError(f"parent {parent} does not exist in {_root(project)}")
    tz, tpath = _find(project, target)
    if tz is not None and tz != "_drafts/":
        raise GuardError(f"target {target} is in {tz or 'the published zone'}: builds write only into _drafts/ (mds new first)")
    tpath = os.path.join(_root(project), "_drafts", target)
    if os.path.exists(os.path.join(tpath, "_build", "DONE")):
        raise GuardError(f"{tpath} already has _build/DONE: this build ran already; start a new draft for another change")
    vm = os.path.join(tpath, "VERSION.md")
    if os.path.exists(vm):
        m = re.search(r"^- parent：`?([^`\n]+)`?", open(vm, encoding="utf-8").read(), re.M)
        if m and re.sub(r"^(_archive|_drafts)/", "", m.group(1).strip()) != parent:
            raise GuardError(f"{target} was made from {m.group(1).strip()}, not from {parent}")
    else:
        os.makedirs(tpath, exist_ok=True)
        open(vm, "w", encoding="utf-8").write(f"# {target}\n\n- 状态：草稿\n- parent：`{pz}{parent}`\n- 建立：{datetime.date.today()}（ds_guard，由构建脚本生成）\n"
                                              f"- 改了什么 / 为什么：（待写）\n")
    b = os.path.join(tpath, "_build")
    os.makedirs(os.path.join(b, "scripts"), exist_ok=True)
    pm = os.path.join(ppath, "metadata.yaml")
    psha = hashlib.sha256(open(pm, "rb").read()).hexdigest() if os.path.isfile(pm) else "(no metadata.yaml)"
    frozen = os.path.join(b, "scripts", os.path.basename(script))
    shutil.copy2(script, frozen)
    os.chmod(frozen, os.stat(frozen).st_mode & ~(stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH))
    with open(os.path.join(b, "BUILD.md"), "a", encoding="utf-8") as f:
        f.write(f"## {datetime.datetime.now():%F %T} on {socket.gethostname()}\n\n"
                f"- 脚本：`{os.path.realpath(script)}` @ {_git_commit(script)}（冻结副本 `_build/scripts/{os.path.basename(script)}`，不要直接运行）\n"
                f"- 命令行参数：`{' '.join(argv)}`\n- parent：`{pz}{parent}`（metadata.yaml sha256 {psha}）\n- target：`_drafts/{target}`\n\n")
    return tpath


def end(target: str, project: str = "instinctmj") -> str:
    tpath = os.path.join(_root(project), "_drafts", _vid(target))
    if not os.path.isdir(os.path.join(tpath, "_build")):
        raise GuardError(f"{tpath}: no _build/ (begin was not called)")
    open(os.path.join(tpath, "_build", "DONE"), "w").write(f"{datetime.datetime.now():%F %T}\n")
    return tpath


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("begin")
    b.add_argument("--parent", required=True)
    b.add_argument("--target", required=True)
    b.add_argument("--script", required=True)
    b.add_argument("--project", default="instinctmj")
    b.add_argument("argv", nargs=argparse.REMAINDER)
    e = sp.add_parser("end")
    e.add_argument("--target", required=True)
    e.add_argument("--project", default="instinctmj")
    a = ap.parse_args()
    try:
        if a.cmd == "begin":
            print(begin(a.parent, a.target, a.script, [x for x in a.argv if x != "--"], a.project))
        else:
            print(end(a.target, a.project))
    except GuardError as err:
        sys.exit(f"ds_guard: {err}")


if __name__ == "__main__":
    main()
