#!/usr/bin/env python3
"""Prune stale local Podman build state (best effort, Podman only).

WHY THIS EXISTS
    `podman build` leaves external buildah working containers behind
    (`podman ps -a --external`, named `<image>-working-container[-N]`).  Those
    containers pin the intermediate images and layers of old builds, so
    `podman image prune -f` can only drop the untagged *leaves* and silently
    skips their pinned parents.  On the `radiance` worker this accumulated 107
    stale containers and 86 old images (~44 GiB reclaimed on 2026-12-25) while
    every `--prune` run appeared to succeed.

WHAT IT DOES
    1. refuses to do anything while another podman/buildah build is running
       (checked by scanning `/proc` for `podman build`, `buildah bud|run|commit`
       or `buildah-oci-runtime`), so a concurrent manual build is never touched;
    2. removes stale external buildah working containers (`-working-container`);
    3. removes every untagged image that is not needed by a tagged image or a
       remaining container, children before parents, with `podman rmi -i` --
       never `-f`, so a still-referenced image is refused rather than broken.

    Tagged images (the pinned ROCm/node bases and any unrelated image such as
    vllm), every image referenced by a remaining container, and the ccache store
    (a `--mount=type=cache` directory, not an image) are untouched.

USAGE
    cleanup-podman.py [--engine podman] [--dry-run]

Exit: 0 on success (cleanup problems are warnings; the caller's push already
succeeded), 2 on usage error.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

WORKING_CONTAINER_RE = re.compile(r"-working-container(?:-\d+)?$")


def _run(engine: str, *args: str, check: bool = True):
    proc = subprocess.run([engine, *args], capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"{engine} {' '.join(args)} failed: "
            f"{(proc.stderr or proc.stdout).strip()}"
        )
    return proc


def _load_json(engine: str, *args: str):
    proc = _run(engine, *args)
    out = (proc.stdout or "").strip()
    if not out:
        return []
    try:
        data = json.loads(out)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{engine} {' '.join(args)} returned invalid JSON: {exc}")
    if data is None:
        return []
    return data if isinstance(data, list) else [data]


def active_build_processes():
    """Return [(pid, cmd)] for podman/buildah build processes other than us."""
    active = []
    me = {os.getpid(), os.getppid()}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        pid = int(name)
        if pid in me:
            continue
        try:
            raw = open(f"/proc/{pid}/cmdline", "rb").read()
        except OSError:
            continue
        if not raw:
            continue
        argv = [a.decode("utf-8", "replace") for a in raw.split(b"\0") if a]
        if not argv:
            continue
        exe = os.path.basename(argv[0])
        rest = argv[1:]
        if exe == "podman" and "build" in rest:
            active.append((pid, " ".join(argv[:4])))
        elif exe == "buildah" and any(a in ("bud", "run", "commit") for a in rest):
            active.append((pid, " ".join(argv[:4])))
        elif exe.startswith("buildah-oci-runtime"):
            active.append((pid, " ".join(argv[:4])))
    return active


def _external_containers(engine: str):
    return _load_json(engine, "ps", "-a", "--external", "--format", "json")


def _all_containers(engine: str):
    normal = _load_json(engine, "ps", "-a", "--format", "json")
    return normal + _external_containers(engine)


def remove_stale_containers(engine: str, dry_run: bool) -> int:
    stale = []
    for cont in _external_containers(engine):
        names = cont.get("Names") or []
        if isinstance(names, str):
            names = [names]
        if not any(WORKING_CONTAINER_RE.search(n or "") for n in names):
            continue
        cid = cont.get("Id") or cont.get("ID")
        if cid:
            stale.append((cid, names[0] if names else cid[:12]))
    if dry_run:
        for cid, nm in stale:
            print(f"would remove container {cid[:12]} {nm}")
        return len(stale)
    removed = 0
    for cid, nm in stale:
        proc = _run(engine, "rm", "-f", cid, check=False)
        if proc.returncode == 0:
            removed += 1
        else:
            print(
                f"WARNING: could not remove stale container {cid[:12]} ({nm}): "
                f"{(proc.stderr or proc.stdout).strip()}",
                file=sys.stderr,
            )
    return removed


def image_deletion_plan(engine: str):
    """Return (child-first delete ids, image metadata map, kept id set)."""
    images = _load_json(engine, "images", "-a", "--format", "json")
    containers = _all_containers(engine)
    by_id = {img["Id"]: img for img in images if img.get("Id")}

    keep = set()

    def keep_chain(iid: str):
        seen = set()
        while iid and iid not in seen:
            seen.add(iid)
            if iid not in by_id:
                matches = [k for k in by_id if k.startswith(iid)]
                if len(matches) != 1:
                    break
                iid = matches[0]
            keep.add(iid)
            iid = by_id.get(iid, {}).get("ParentId") or ""

    for iid, img in by_id.items():
        repo = img.get("Repository") or "<none>"
        tag = img.get("Tag") or "<none>"
        if repo != "<none>" or tag != "<none>" or img.get("RepoDigests"):
            keep_chain(iid)
    for cont in containers:
        ref = cont.get("ImageID") or cont.get("Image") or ""
        if ref:
            keep_chain(ref)
    for iid in list(keep):
        keep_chain(iid)

    children = {}
    for iid, img in by_id.items():
        parent = img.get("ParentId") or ""
        if parent in by_id:
            children.setdefault(parent, []).append(iid)

    order = []
    visited = set()

    def visit(iid: str):
        if iid in visited:
            return
        visited.add(iid)
        for ch in children.get(iid, []):
            visit(ch)
        order.append(iid)

    for iid, img in by_id.items():
        if not (img.get("ParentId") or ""):
            visit(iid)
    for iid in by_id:
        visit(iid)

    return [iid for iid in order if iid not in keep], by_id, keep


def main(argv) -> int:
    ap = argparse.ArgumentParser(
        description="Prune stale Podman buildah working containers and unused untagged images."
    )
    ap.add_argument("--engine", default="podman", help="container engine (default: podman)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, remove nothing")
    args = ap.parse_args(argv)

    active = active_build_processes()
    if active:
        print(
            f"cleanup-podman: another podman/buildah build is running (pid {active[0][0]}); skipping"
        )
        return 0

    try:
        ncont = remove_stale_containers(args.engine, args.dry_run)
        if ncont:
            verb = "would remove" if args.dry_run else "removed"
            print(f"cleanup-podman: {verb} {ncont} stale buildah working container(s)")

        delete, by_id, keep = image_deletion_plan(args.engine)
        if not delete:
            print("cleanup-podman: no unused untagged images to remove")
            return 0
        if args.dry_run:
            for iid in delete:
                img = by_id.get(iid, {})
                print(
                    f"would remove image {iid[:12]} size={img.get('VirtualSize', '?')} "
                    f"parent={(img.get('ParentId') or '')[:12]}"
                )
            print(
                f"cleanup-podman: would remove {len(delete)} unused image(s), keep {len(keep)}"
            )
            return 0

        removed = 0
        warned = 0
        for iid in delete:
            proc = _run(args.engine, "rmi", "-i", iid, check=False)
            if proc.returncode == 0:
                removed += 1
                continue
            err = (proc.stderr or proc.stdout or "").strip()
            low = err.lower()
            if "no such image" in low or "image not known" in low:
                continue
            warned += 1
            print(
                f"WARNING: could not remove image {iid[:12]}: "
                f"{err.splitlines()[0] if err else 'unknown error'}",
                file=sys.stderr,
            )
        print(
            f"cleanup-podman: removed {removed} unused untagged image(s), "
            f"kept {len(keep)} tagged/in-use image(s)"
            + (f" ({warned} warning(s))" if warned else "")
        )
    except Exception as exc:  # best-effort: never fail the build's prune
        print(f"WARNING: cleanup-podman: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
