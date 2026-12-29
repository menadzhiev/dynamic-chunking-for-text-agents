"""Independent worker reservations and token checks use subprocesses and fixture files only."""

import importlib
import json
import os
import select
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from test_trajectory_collection import episode_for

collection = importlib.import_module("tasks.01_zero_shot.prod.trajectory_collection.collection")
claims = importlib.import_module("tasks.01_zero_shot.prod.trajectory_collection.claims")
registry = importlib.import_module("tasks.01_zero_shot.prod.trajectory_collection.token_registry")
monitoring = importlib.import_module("tasks.01_zero_shot.prod.collection_analysis.monitoring")
ROOT = Path(__file__).resolve().parents[1]


class TokenRegistryTests(unittest.TestCase):
    def test_identifiers_resolve_to_independent_files_and_reject_path_injection(self):
        self.assertEqual(registry.token_path("11").name, "immers_cloud_11.txt")
        self.assertEqual(registry.token_path(12).name, "immers_cloud_12.txt")
        self.assertNotEqual(registry.token_path("11"), registry.token_path("12"))
        for value in (True, "../11", "1", "11/12", "", "abc", "11.txt"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                registry.token_path(value)
        with self.assertRaisesRegex(ValueError, "does not match"):
            registry.resolve_selection(token_id="12", token_file=registry.token_path("11"))

    def test_missing_empty_and_whitespace_keys_fail_without_disclosing_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "immers_cloud_12.txt"
            with self.assertRaises(FileNotFoundError):
                registry.validate_token_file(path)
            for contents in ("", " \n\t"):
                path.write_text(contents)
                with self.assertRaisesRegex(ValueError, "empty token file"):
                    registry.validate_token_file(path)
            path.write_text("fixture-key-not-a-real-token")
            self.assertEqual(registry.validate_token_file(path), path)


class ProcessClaimTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.results = Path(self.tmp.name) / "results"
        self.items = collection.build_plan([100], ["place_table"])
        self.owner = {"token_id": "12", "worker_id": "parent-worker", "pid": os.getpid()}

    def start_owner(self):
        script = '''
import importlib,json,os,sys
c=importlib.import_module("tasks.01_zero_shot.prod.trajectory_collection.claims")
item=json.loads(sys.argv[2])
with c.trajectory_claim(sys.argv[1],item,{"token_id":"11","worker_id":"child-worker","pid":os.getpid()}) as owner:
    assert owner is not None
    print("CLAIMED",flush=True)
    sys.stdin.read(1)
'''
        child = subprocess.Popen([sys.executable, "-c", script, str(self.results), json.dumps(self.items[0])],
                                 cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, text=True)
        def cleanup():
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=5)
            for handle in (child.stdin, child.stdout, child.stderr):
                handle.close()
        self.addCleanup(cleanup)
        ready, _, _ = select.select([child.stdout], [], [], 10)
        self.assertTrue(ready, "The fixture worker did not acquire its reservation.")
        self.assertEqual(child.stdout.readline().strip(), "CLAIMED")
        return child

    def test_two_processes_cannot_reserve_the_same_trajectory_but_can_reserve_different_seeds(self):
        self.start_owner()
        owner = claims.active_claim(self.results, self.items[0])
        self.assertEqual(owner["token_id"], "11")
        with claims.trajectory_claim(self.results, self.items[0], self.owner) as reservation:
            self.assertIsNone(reservation)
        with claims.trajectory_claim(self.results, self.items[1], self.owner) as reservation:
            self.assertIsNotNone(reservation)
            self.assertEqual(claims.active_claim(self.results, self.items[1])["token_id"], "12")
        rows = collection.scan_results(self.results, worlds=[100], tasks=["place_table"])
        self.assertEqual([row["status"] for row in rows], ["running", "missing"])
        self.assertEqual(rows[0]["token_id"], "11")

    def test_crashed_process_releases_reservation_without_deleting_its_lock_file(self):
        child = self.start_owner()
        path = claims.claim_path(self.results, self.items[0])
        inode = path.stat().st_ino
        child.kill()
        child.wait(timeout=5)
        self.assertIsNone(claims.active_claim(self.results, self.items[0]))
        with claims.trajectory_claim(self.results, self.items[0], self.owner) as reservation:
            self.assertIsNotNone(reservation)
            self.assertEqual(path.stat().st_ino, inode)
            self.assertEqual(claims.active_claim(self.results, self.items[0])["token_id"], "12")

    def test_scanning_unstarted_results_does_not_create_claim_files(self):
        collection.scan_results(self.results, worlds=[100], tasks=["place_table"])
        self.assertFalse(self.results.exists())

    def test_monitor_detects_active_owner_and_released_incomplete_file(self):
        child = self.start_owner()
        episode = episode_for(self.items[0])
        episode["status"] = "running"
        episode["collection_worker"] = {"token_id": "11", "worker_id": "child-worker"}
        path = collection.trajectory_path(self.results, self.items[0])
        collection.atomic_json(path, episode)
        monitor = monitoring.CollectionMonitor(self.results, worlds=[100], tasks=["place_table"])
        row = monitor.refresh().iloc[0]
        self.assertEqual(row["status"], "running")
        self.assertEqual(row["token_id"], "11")
        # Simulate the worker's crash without modifying its last checkpoint.
        child.kill()
        child.wait(timeout=5)
        released = monitor.refresh().iloc[0]
        self.assertEqual(released["status"], "incomplete")
        self.assertIsNone(released["worker_id"])
        with claims.trajectory_claim(self.results, self.items[0], self.owner) as reservation:
            self.assertIsNotNone(reservation)
