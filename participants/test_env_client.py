"""Submit your policy to the shared Grand Prix GPU test environment.

    export GP_TEST_ENV_URL=https://<workspace>--grand-prix-test-env.modal.run
    export GP_TEST_ENV_TOKEN=<your team token>
    python -m participants.test_env_client submit --source my_policy \
      --weights my_policy/weights --entry-point driver:Driver --track Spielberg --wait
    python -m participants.test_env_client list

Each run is an Isaac test weekend (qualifying, then a 4-lap race with a pit
stop) against the CV planner on a Devin T4, with no network access.
"""

from __future__ import annotations

import argparse
import errno
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
from tempfile import NamedTemporaryFile
import time
from urllib import error, parse, request

SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache", "node_modules"}
NO_HARD_LINK = {errno.EACCES, errno.EPERM, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EXDEV}
NO_WINDOWS_HARD_LINK = {1, 17, 50, 1314}


def bundle(source: Path, weights: Path | None) -> bytes:
    """Pack ``source/`` and ``weights/`` as the environment expects them."""
    buffer = io.BytesIO()
    weights = weights.resolve() if weights else None
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        def add_tree(root: Path, prefix: str, skip: Path | None = None) -> None:
            for path in sorted(root.rglob("*")):
                relative = path.relative_to(root)
                if any(part in SKIP_DIRS for part in relative.parts) or path.suffix == ".pyc":
                    continue
                if skip is not None and (path.resolve() == skip or skip in path.resolve().parents):
                    continue
                if path.is_file() and not path.is_symlink():
                    archive.add(path, f"{prefix}/{relative.as_posix()}", recursive=False)
        add_tree(source.resolve(), "source", skip=weights)
        if weights:
            add_tree(weights, "weights")
    return buffer.getvalue()


def open_response(url: str, token: str, method: str, path: str, body: bytes | None = None, query=None):
    target = url.rstrip("/") + path + ("?" + parse.urlencode(query) if query else "")
    req = request.Request(target, data=body, method=method, headers={
        "Authorization": f"Bearer {token}", "Content-Type": "application/gzip"})
    try:
        return request.urlopen(req, timeout=120)
    except error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        raise SystemExit(f"{exc.code}: {detail}") from None


def call(url: str, token: str, method: str = "GET", path: str = "/runs", body: bytes | None = None, query=None):
    with open_response(url, token, method, path, body, query) as response:
        return json.loads(response.read())


def publish_download(partial: Path, output: Path) -> None:
    try:
        os.link(partial, output)
        return
    except OSError as exc:
        if exc.errno not in NO_HARD_LINK and getattr(exc, "winerror", None) not in NO_WINDOWS_HARD_LINK:
            raise
    reservation = output.open("xb")
    try:
        reservation.close()
        os.replace(partial, output)
    finally:
        if partial.exists():
            output.unlink(missing_ok=True)


def download_replay(url: str, token: str, run_id: str, output: Path) -> None:
    with open_response(url, token, "GET", f"/runs/{parse.quote(run_id, safe='')}/replay") as response:
        length = response.headers.get("Content-Length")
        partial = None
        try:
            with NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.", delete=False) as file:
                partial = Path(file.name)
                shutil.copyfileobj(response, file)
                if length is not None and (not length.isdecimal() or file.tell() != int(length)):
                    raise OSError("incomplete replay download")
            publish_download(partial, output)
        finally:
            if partial is not None:
                partial.unlink(missing_ok=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default=os.environ.get("GP_TEST_ENV_URL"))
    parser.add_argument("--token", default=os.environ.get("GP_TEST_ENV_TOKEN"))
    commands = parser.add_subparsers(dest="command", required=True)
    submit = commands.add_parser("submit")
    submit.add_argument("--source", type=Path, required=True)
    submit.add_argument("--weights", type=Path)
    submit.add_argument("--entry-point", required=True)
    submit.add_argument("--track", default="Spielberg")
    submit.add_argument("--seed", type=int, default=0)
    submit.add_argument("--wait", action="store_true", help="poll until the run finishes")
    status = commands.add_parser("status")
    status.add_argument("run_id")
    status.add_argument("--wait", action="store_true")
    commands.add_parser("list")
    replay = commands.add_parser("replay", help="download your run's MP4")
    replay.add_argument("run_id")
    replay.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.url or not args.token:
        parser.error("set GP_TEST_ENV_URL and GP_TEST_ENV_TOKEN (or pass --url and --token)")
    if args.command == "list":
        print(json.dumps(call(args.url, args.token), indent=2))
        return 0
    if args.command == "replay":
        try:
            download_replay(args.url, args.token, args.run_id, args.output)
        except OSError as exc:
            parser.error(str(exc))
        print(args.output)
        return 0
    if args.command == "submit":
        run = call(args.url, args.token, "POST", body=bundle(args.source, args.weights),
                   query={"entry_point": args.entry_point, "track": args.track, "seed": args.seed})
        print(f"submitted {run['run_id']}", file=sys.stderr)
    else:
        run = call(args.url, args.token, path=f"/runs/{parse.quote(args.run_id)}")
    while args.wait and run["status"] not in ("succeeded", "failed"):
        time.sleep(30)
        run = call(args.url, args.token, path=f"/runs/{parse.quote(run['run_id'])}")
    print(json.dumps(run, indent=2))
    return 1 if run["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
