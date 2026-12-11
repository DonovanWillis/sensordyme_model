"""Label Studio (Apache-2.0, local, no Docker): the human annotation step.

    # one-off: the tools venv (see docs/datasets/ANNOTATION_WORKFLOW.md)
    python -m dataops.labelstudio smoke                       # headless end-to-end round trip
    python -m dataops.labelstudio serve                       # for a human: http://127.0.0.1:8093
    python -m dataops.labelstudio to-coco EXPORT.json --dataset NAME --version V

The server runs from ``tools/labelstudio-venv`` with its database and media under
``tools/labelstudio-data`` in the data root, bound to 127.0.0.1, analytics off,
serving images IN PLACE from the data root (``LABEL_STUDIO_LOCAL_FILES_*``) --
nothing is uploaded or copied. Credentials are generated once and kept in
``tools/labelstudio-data/credentials.json`` (0600).

``to_coco`` converts a Label Studio JSON export into COCO json: only
``annotations`` (human work) become ground truth; ``predictions`` (model
pre-annotations) are never read; cancelled/skipped annotations are dropped;
each image records the annotator (hashed) and the task's reasons. Output goes
to ``annotations/<dataset>/<version>/`` (a new version every time; existing
versions are refused).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

from dataops import classes, paths

PORT = 8093
HOST = "127.0.0.1"


def label_config(names: list[str]) -> str:
    labels = "".join(f'<Label value="{n}"/>' for n in names)
    return (f'<View><Image name="image" value="$image" zoom="true"/>'
            f'<RectangleLabels name="label" toName="image">{labels}</RectangleLabels></View>')


def _ls_dir() -> Path:
    d = paths.sub("tools", "labelstudio-data")
    d.mkdir(parents=True, exist_ok=True)
    d.chmod(0o700)
    return d


def credentials() -> dict:
    path = _ls_dir() / "credentials.json"
    if not path.exists():
        creds = {"username": "annotator@localhost.invalid", "password": secrets.token_urlsafe(18),
                 "token": secrets.token_hex(20)}
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(creds, f)
    return json.loads(path.read_text())


def server_env() -> dict:
    env = dict(os.environ)
    env.update({
        "LABEL_STUDIO_BASE_DATA_DIR": str(_ls_dir()),
        "LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED": "true",
        "LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT": str(paths.data_root()),
        "LABEL_STUDIO_ENABLE_LEGACY_API_TOKEN": "true",
        "LABEL_STUDIO_DISABLE_SIGNUP_WITHOUT_LINK": "true",
        "COLLECT_ANALYTICS": "false", "LABEL_STUDIO_COLLECT_ANALYTICS": "false",
        "SENTRY_DSN": "", "FRONTEND_SENTRY_DSN": "",
    })
    return env


def start_server(log: Path) -> subprocess.Popen:
    exe = paths.sub("tools", "labelstudio-venv", "bin", "label-studio")
    c = credentials()
    cmd = [str(exe), "start", "--no-browser", "--port", str(PORT), "--internal-host", HOST,
           "--data-dir", str(_ls_dir()), "--username", c["username"], "--password", c["password"],
           "--user-token", c["token"]]
    out = log.open("w")
    return subprocess.Popen(cmd, env=server_env(), stdout=out, stderr=subprocess.STDOUT)  # noqa: S603


def api(method: str, path: str, body=None, *, raw: bool = False, timeout: float = 60):
    c = credentials()
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://{HOST}:{PORT}{path}", data=data, method=method,
                                 headers={"Authorization": f"Token {c['token']}",
                                          "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - localhost only
        payload = r.read()
        return payload if raw else (json.loads(payload) if payload else None)


def wait_ready(proc: subprocess.Popen, timeout: float = 240) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("label-studio exited during startup (see its log)")
        try:
            with urllib.request.urlopen(f"http://{HOST}:{PORT}/health", timeout=5) as r:
                if r.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(2)
    raise TimeoutError("label-studio did not become healthy")


def to_coco(export: list[dict], categories: list[str]) -> dict:
    """Human annotations only -> COCO json (pixel xywh)."""
    cat_id = {n: i + 1 for i, n in enumerate(categories)}
    images, anns, skipped = [], [], 0
    for task in export:
        human = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
        if not human:
            skipped += 1
            continue
        a = human[-1]  # latest human submission wins
        image_id = len(images) + 1
        rel = str(task["data"]["image"]).split("?d=", 1)[-1]
        width = height = None
        for r in a.get("result", []):
            if r.get("type") != "rectanglelabels":
                continue
            width, height = r["original_width"], r["original_height"]
            v = r["value"]
            for label in v["rectanglelabels"]:
                if label not in cat_id:
                    continue
                x, y = v["x"] * width / 100, v["y"] * height / 100
                w, h = v["width"] * width / 100, v["height"] * height / 100
                anns.append({"id": len(anns) + 1, "image_id": image_id, "category_id": cat_id[label],
                             "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                             "area": round(w * h, 2), "iscrowd": 0})
        annotator = hashlib.sha256(str(a.get("completed_by")).encode()).hexdigest()[:12]
        images.append({"id": image_id, "file_name": rel, "width": width, "height": height,
                       "label_source": "human", "annotator": annotator, "ls_task": task.get("id"),
                       "reasons": task["data"].get("reasons", [])})
    return {"images": images, "annotations": anns, "categories": [{"id": i, "name": n} for n, i in cat_id.items()],
            "info": {"source": "label-studio export (annotations only; predictions ignored)",
                     "converted_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                     "tasks_without_human_annotation": skipped}}


def write_version(coco: dict, dataset: str, version: str) -> Path:
    out = paths.sub("annotations", dataset, version)
    if out.exists():
        raise FileExistsError(f"annotations/{dataset}/{version} exists: versions are immutable")
    out.mkdir(parents=True)
    body = json.dumps(coco, indent=1)
    (out / "instances.json").write_text(body)
    (out / "dataset.json").write_text(json.dumps({
        "schema": "sensordyme.annotation-version/1", "dataset": dataset, "version": version,
        "images": len(coco["images"]), "annotations": len(coco["annotations"]),
        "sha256": hashlib.sha256(body.encode()).hexdigest()}, indent=1))
    return out


def smoke(tasks_file: Path, n: int = 5) -> dict:
    """Start LS, create a project, import n review tasks, check an image is served, submit one
    scripted annotation (a stand-in for the human), export, convert, stop. Returns a summary."""
    log = paths.sub("logs", "labelstudio-smoke.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    proc = start_server(log)
    summary: dict = {}
    try:
        t0 = time.monotonic()
        wait_ready(proc)
        summary["startup_s"] = round(time.monotonic() - t0, 1)
        names = sorted(set(classes.COCO80))
        project = api("POST", "/api/projects", {"title": f"sd-smoke-{int(time.time())}",
                                                 "label_config": label_config(names)})
        pid = project["id"]
        tasks = json.loads(tasks_file.read_text())[:n]
        # LS serves local files only under a registered storage strictly below the document root
        rels = [str(t["data"]["image"]).split("?d=", 1)[-1] for t in tasks]
        storage = paths.data_root() / os.path.commonpath([str(Path(r).parent) for r in rels])
        api("POST", "/api/storages/localfiles", {"project": pid, "path": str(storage), "use_blob_urls": False,
                                                 "title": "images in place (never synced)"})
        api("POST", f"/api/projects/{pid}/import", tasks)
        listed = api("GET", f"/api/tasks?project={pid}&page_size={n}")
        listed = listed["tasks"] if isinstance(listed, dict) else listed
        summary["tasks_imported"] = len(listed)
        first = listed[0]
        img = api("GET", first["data"]["image"], raw=True)
        summary["image_served_bytes"] = len(img)
        import io

        from PIL import Image

        w, h = Image.open(io.BytesIO(img)).size
        api("POST", f"/api/tasks/{first['id']}/annotations", {"result": [{
            "from_name": "label", "to_name": "image", "type": "rectanglelabels", "original_width": w,
            "original_height": h, "value": {"x": 10, "y": 10, "width": 20, "height": 30, "rotation": 0,
                                            "rectanglelabels": ["person"]}}]})
        export = json.loads(api("GET", f"/api/projects/{pid}/export?exportType=JSON&download_all_tasks=true",
                                raw=True))
        coco = to_coco(export, names)
        version = "smoke-" + dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%S")
        out = write_version(coco, "labelstudio-smoke", version)
        summary.update({"exported_tasks": len(export), "coco_images": len(coco["images"]),
                        "coco_annotations": len(coco["annotations"]),
                        "tasks_without_human_annotation": coco["info"]["tasks_without_human_annotation"],
                        "written": paths.relative(out)})
        api("DELETE", f"/api/projects/{pid}")
        summary["project_deleted"] = True
    finally:
        proc.terminate()
        try:
            proc.wait(20)
        except subprocess.TimeoutExpired:
            proc.kill()
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke")
    s.add_argument("--tasks", default="evaluation/fiftyone/coco-val50-damo-t/labelstudio_tasks.json")
    s.add_argument("-n", type=int, default=5)
    sub.add_parser("serve")
    c = sub.add_parser("to-coco")
    c.add_argument("export")
    c.add_argument("--dataset", required=True)
    c.add_argument("--version", required=True)
    args = p.parse_args(argv)
    if args.cmd == "smoke":
        print(json.dumps(smoke(paths.data_root() / args.tasks, args.n), indent=1))
    elif args.cmd == "serve":
        proc = start_server(paths.sub("logs", "labelstudio.log"))
        wait_ready(proc)
        print(f"Label Studio on http://{HOST}:{PORT} (credentials: tools/labelstudio-data/credentials.json)")
        proc.wait()
    else:
        export = json.loads(Path(args.export).read_text())
        out = write_version(to_coco(export, list(classes.COCO80) + list(classes.EXTRA)), args.dataset, args.version)
        print(paths.relative(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
