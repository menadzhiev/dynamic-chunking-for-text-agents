"""OS-backed per-trajectory reservations shared by independent collection processes."""

import fcntl
import json
import time
from contextlib import contextmanager
from pathlib import Path


def claim_path(results_dir, item):
    name = (f"{item['task']}_env_seed_{item['environment_seed']}"
            f"_gen_seed_{item['generation_seed']}.lock")
    return Path(results_dir) / "_claims" / name


def active_claim(results_dir, item):
    """Return an active owner; stale metadata alone never makes a trajectory busy."""
    try:
        handle = claim_path(results_dir, item).open("r", encoding="utf-8")
    except FileNotFoundError:
        return None
    with handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            try:
                owner = json.load(handle)
                return owner if isinstance(owner, dict) else {"token_id": None, "worker_id": None}
            except (ValueError, UnicodeError):
                # The owner may still be writing its first metadata bytes.
                return {"token_id": None, "worker_id": None}
        return None


@contextmanager
def trajectory_claim(results_dir, item, owner):
    """Never unlink lock files: replacing their inodes would allow duplicate owners."""
    path = claim_path(results_dir, item)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        acquired = False
        for _ in range(10):
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except BlockingIOError:
                if active_claim(results_dir, item) is not None:
                    break
                # A brief read-only status probe should not make available work look occupied.
                time.sleep(0.001)
        if not acquired:
            yield None
            return
        handle.seek(0)
        handle.truncate()
        identity = {key: item[key] for key in ("task", "environment_seed", "generation_seed", "max_steps")}
        json.dump({**owner, **identity}, handle)
        handle.flush()
        try:
            yield owner
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
