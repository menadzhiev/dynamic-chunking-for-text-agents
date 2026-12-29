"""Read-only, incremental statistics for the fixed trajectory collection."""

import json
import math
from importlib import import_module, reload
from pathlib import Path

import pandas as pd

collection = import_module("tasks.01_zero_shot.prod.trajectory_collection.collection")
if not hasattr(collection, "known_results_dirs"):
    collection = reload(collection)
TOKEN_PARTS = ("prompt", "completion", "total", "cached_prompt", "native_reasoning", "reasoning", "action")
BYTE_PARTS = ("prompt_text", "response", "thinking", "reasoning", "action")


def observed_sum(values):
    values = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    return sum(values) if values else None


def ratio(a, b):
    return a / b if a is not None and b else None


class CollectionMonitor:
    def __init__(self, results_dir=None, *, worlds=None, tasks=None, include_other_providers=True):
        self.results_dir = Path(collection.RESULTS_DIR if results_dir is None else results_dir)
        self.include_other_providers = include_other_providers
        current = collection.refresh_world_pool()
        selected = None if worlds is None else tuple(worlds)
        self._follow_world_pool = selected is None or selected == current
        self.plan = collection.build_plan(current if selected is None else selected, tasks)
        self._tasks = tuple(dict.fromkeys(item["task"] for item in self.plan))
        self._cache = {}

    def _read(self, path, item, protocol_id, model_name, results_dir):
        owner = collection.active_claim(results_dir, item)
        ownership = {"token_id": owner.get("token_id") if owner else None,
                     "worker_id": owner.get("worker_id") if owner else None}
        try:
            stat = path.stat()
        except FileNotFoundError:
            self._cache.pop(path, None)
            return {**item, **ownership, "status": "running" if owner is not None else "missing",
                    "path": str(path), "problem": None}
        signature = (stat.st_mtime_ns, stat.st_size, protocol_id, model_name,
                     owner is not None, ownership["worker_id"])
        if path in self._cache and self._cache[path][0] == signature:
            return dict(self._cache[path][1])
        row = {**item, **ownership, "status": "incomplete", "path": str(path), "problem": None}
        try:
            episode = json.loads(path.read_text(encoding="utf-8"))
            saved_worker = (episode.get("collection_worker") or {}).get("worker_id")
            row["active_checkpoint"] = bool(owner and owner.get("worker_id")
                                            and saved_worker == owner.get("worker_id"))
            row["problem"] = collection.completion_problem(episode, item, protocol_id, model_name=model_name)
            same_protocol = protocol_id is None or episode.get("collection_protocol_id") in protocol_id
            cfg = episode.get("config") or {}
            same_identity = (episode.get("schema_version") == "cmc.trajectory.v3"
                             and episode.get("model") == model_name
                             and all(cfg.get(k) == item[k] for k in collection.RUN_KEYS))
            if not same_protocol or not same_identity:
                row["status"] = "incompatible"
            elif row["problem"] is None:
                row["status"] = "complete"
            elif owner is not None or (episode.get("status") == "running" and not episode.get("collection_worker")):
                row["status"] = "running"
            summary = episode.get("summary") or {}
            steps = episode.get("steps", [])
            row.update(success=summary.get("success"), stop_reason=summary.get("stop_reason"),
                       decisions=len(steps), actions=sum(s.get("executed_action") is not None for s in steps),
                       elapsed_seconds=episode.get("elapsed_seconds"),
                       generation_seconds=observed_sum([s.get("generation_seconds") for s in steps]),
                       total_reward=summary.get("total_reward"), total_cost=summary.get("total_cost"),
                       violations=summary.get("constraint_violations"),
                       cost_measured_actions=summary.get("cost_measured_steps"),
                       updated_at=pd.Timestamp(stat.st_mtime_ns, unit="ns", tz="UTC"))
            for part in TOKEN_PARTS:
                values = []
                for s in steps:
                    measurement = s.get("measurements") or {}
                    value = (measurement.get("tokens") or {}).get(part)
                    if value is None:
                        usage = s.get("usage") or {}
                        key = {"prompt": "prompt_tokens", "completion": "completion_tokens",
                               "total": "total_tokens"}.get(part)
                        if key:
                            value = usage.get(key)
                        elif part == "cached_prompt":
                            value = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                        elif part == "native_reasoning":
                            value = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
                    values.append(value)
                row[f"{part}_tokens_observed"] = observed_sum(values)
                row[f"{part}_measured_steps"] = sum(v is not None for v in values)
                if part in {"reasoning", "action"}:
                    pairs = [(s.get(part if part == "reasoning" else "predicted_action"), v)
                             for s, v in zip(steps, values) if v is not None]
                    pairs = [(text, v) for text, v in pairs if text is not None]
                    row[f"{part}_paired_bytes"] = observed_sum([len(t.encode("utf-8")) for t, _ in pairs])
                    row[f"{part}_paired_tokens"] = observed_sum([v for _, v in pairs])
            for part in BYTE_PARTS:
                source = "predicted_action" if part == "action" else part
                values = [(s.get("measurements") or {}).get("bytes", {}).get(part) for s in steps]
                if part != "prompt_text":
                    values = [v if v is not None else len(s[source].encode("utf-8"))
                              if s.get(source) is not None else None for s, v in zip(steps, values)]
                row[f"{part}_bytes_observed"] = observed_sum(values)
                row[f"{part}_bytes_measured_steps"] = sum(v is not None for v in values)
            row["reasoning_words_observed"] = observed_sum([
                len(s["reasoning"].split()) for s in steps if s.get("reasoning") is not None
            ])
        except (OSError, UnicodeError, ValueError, TypeError, AttributeError, KeyError) as exc:
            row = {**item, **ownership, "status": "running" if owner is not None else "incomplete",
                   "path": str(path), "problem": str(exc)}
        self._cache[path] = signature, dict(row)
        return row

    def refresh(self):
        if self._follow_world_pool:
            self.plan = collection.build_plan(collection.refresh_world_pool(), self._tasks)
        provider = next((name for name in collection.PROVIDERS
                         if collection.default_results_dir(name).resolve() == self.results_dir.resolve()),
                        "immers_cloud")
        self.results_dirs = [self.results_dir]
        if self.include_other_providers:
            self.results_dirs.extend(collection.compatible_collection_dirs(self.results_dir, provider=provider))
        current_paths = {collection.trajectory_path(directory, item)
                         for directory in self.results_dirs for item in self.plan}
        self._cache = {path: value for path, value in self._cache.items() if path in current_paths}
        manifest = collection.load_manifest(self.results_dir)
        candidates = []
        manifests = []
        for directory in self.results_dirs:
            source_manifest = collection.load_manifest(directory)
            if source_manifest:
                manifests.append(source_manifest)
            protocol_id = collection.manifest_protocol_ids(source_manifest) if source_manifest else None
            model_name = source_manifest["protocol"]["model"] if source_manifest else collection.MODEL_NAME
            source_provider = (source_manifest["protocol"].get("provider", "immers_cloud")
                               if source_manifest else next((name for name, path in collection.known_results_dirs()
                               if path.resolve() == directory.resolve()), provider))
            max_tokens = (source_manifest["protocol"]["settings"]["generation"]["max_tokens"]
                          if source_manifest else None)
            candidates.append([
                {**self._read(collection.trajectory_path(directory, item), item, protocol_id, model_name,
                              directory), "provider": source_provider, "max_tokens": max_tokens,
                 "experiment": directory.name}
                for item in self.plan
            ])
        priority = {"complete": 4, "running": 3, "incomplete": 2, "incompatible": 1, "missing": 0}

        def rank(row):
            if row["status"] == "complete":
                return (priority["complete"], False, 0)
            return (priority[row["status"]], row.get("active_checkpoint", False),
                    row.get("decisions", -1))

        # One outcome per task/world/generation, retaining the winning file's own protocol and usage.
        self.episodes = pd.DataFrame.from_records([max(options, key=rank) for options in zip(*candidates)])
        self.manifest = manifest or next(iter(manifests), None)
        self.manifests = manifests
        return self.episodes.copy()

    def _rows(self):
        if not hasattr(self, "episodes"):
            self.refresh()
        return self.episodes

    def performance(self):
        rows = []
        for task, group in self._rows().groupby("task", sort=False):
            valid = group.loc[group.status == "complete"]
            success = int(valid.get("success", pd.Series(dtype=bool)).eq(True).sum())
            reasons = valid.get("stop_reason", pd.Series(dtype=str))
            def mean(column):
                return valid[column].mean() if column in valid else None
            rows.append({
                "task": task, "planned": len(group), "completed": len(valid), "successes": success,
                **{f"completed_{provider}": int(valid["provider"].eq(provider).sum())
                   for provider in collection.PROVIDERS},
                "sr": ratio(success, len(valid)),
                "death": int(reasons.isin(["death", "lava"]).sum()),
                "limit": int(reasons.isin(["step_limit", "environment_time_limit"]).sum()),
                **{status: int(group.status.eq(status).sum())
                   for status in ("running", "incomplete", "incompatible", "missing")},
                "decisions_mean": mean("decisions"), "actions_mean": mean("actions"),
                "reward_mean": mean("total_reward"), "cost_mean": mean("total_cost"),
                "violation_rate": ratio(observed_sum(valid.get("violations", [])),
                                        observed_sum(valid.get("cost_measured_actions", []))),
                "cost_action_coverage": ratio(observed_sum(valid.get("cost_measured_actions", [])),
                                              observed_sum(valid.get("actions", []))),
                "cost_measured_episodes": int(valid["total_cost"].notna().sum())
                if "total_cost" in valid else 0,
                "generation_seconds_mean": mean("generation_seconds"),
            })
        return pd.DataFrame(rows)

    def usage(self, *, completed_only=True):
        table = self._rows()
        if completed_only:
            table = table.loc[table.status == "complete"]
        else:
            table = table.loc[table.status.isin(["complete", "running", "incomplete"])]
        rows = []
        for task in dict.fromkeys(item["task"] for item in self.plan):
            group = table.loc[table.task == task]
            steps = observed_sum(group.get("decisions", []))
            row = {"task": task, "episodes": len(group), "decisions": steps}
            for part in TOKEN_PARTS:
                total = observed_sum(group.get(f"{part}_tokens_observed", []))
                measured = observed_sum(group.get(f"{part}_measured_steps", []))
                row[f"{part}_tokens_observed"] = total
                row[f"{part}_coverage"] = ratio(measured, steps)
                row[f"{part}_tokens_mean_per_measured_step"] = ratio(total, measured)
                row[f"{part}_tokens_mean_per_episode"] = ratio(total, len(group)) if measured == steps else None
            for part in BYTE_PARTS:
                total = observed_sum(group.get(f"{part}_bytes_observed", []))
                measured = observed_sum(group.get(f"{part}_bytes_measured_steps", []))
                row[f"{part}_bytes_mean_per_measured_step"] = ratio(total, measured)
            for part in ("reasoning", "action"):
                row[f"{part}_bytes_per_token"] = ratio(
                    observed_sum(group.get(f"{part}_paired_bytes", [])),
                    observed_sum(group.get(f"{part}_paired_tokens", [])),
                )
            row["reasoning_words_mean"] = ratio(
                observed_sum(group.get("reasoning_words_observed", [])),
                observed_sum(group.get("reasoning_bytes_measured_steps", [])),
            )
            row["generation_seconds_observed"] = observed_sum(group.get("generation_seconds", []))
            row["generation_seconds_per_request"] = ratio(row["generation_seconds_observed"], steps)
            rows.append(row)
        return pd.DataFrame(rows)

    def world_status(self):
        return (self._rows().pivot(index=["task", "environment_seed"], columns="generation_seed", values="status")
                .rename(columns={0: "gen_seed_0", 1: "gen_seed_1"})
                .rename_axis(columns=None).reset_index())

    def settings(self):
        if not hasattr(self, "manifest"):
            self.refresh()
        from shared.config import load_experiment_config
        if self.manifest:
            protocol = self.manifest["protocol"]
            return pd.json_normalize({"protocol_state": "frozen", "model": protocol["model"],
                                      "results_dirs": [str(path) for path in self.results_dirs],
                                      "configured_max_tokens": load_experiment_config()["generation"]["max_tokens"],
                                      "observed_max_tokens": sorted({
                                          m["protocol"]["settings"]["generation"]["max_tokens"]
                                          for m in self.manifests
                                      }),
                                      "world_pool_size": len(protocol["world_seeds"]),
                                      "selected_worlds": len({item["environment_seed"] for item in self.plan}),
                                      "last_environment_seed": protocol["world_seeds"][-1],
                                      "generation_seeds": protocol["generation_seeds"],
                                      **protocol["settings"], "task_limits": protocol["task_limits"]})
        config = load_experiment_config()
        return pd.json_normalize({"protocol_state": "not_started", "model": collection.MODEL_NAME,
                                  "results_dirs": [str(path) for path in self.results_dirs],
                                  "configured_max_tokens": config["generation"]["max_tokens"],
                                  "world_pool_size": len(collection.refresh_world_pool()),
                                  "selected_worlds": len({item["environment_seed"] for item in self.plan}),
                                  "last_environment_seed": collection.WORLD_SEEDS[-1],
                                  "generation_seeds": list(collection.GENERATION_SEEDS),
                                  **{k: v for k, v in config.items() if k not in collection.RUN_KEYS},
                                  "task_limits": collection.TASK_LIMITS})

    def plots(self):
        import matplotlib.pyplot as plt

        performance, usage = self.performance(), self.usage()
        fig, axes = plt.subplots(2, 2, figsize=(14, 8))
        labels = performance.task.tolist()
        performance.set_index("task")[["completed", "running", "incomplete", "incompatible", "missing"]].plot.bar(
            stacked=True, ax=axes[0, 0], title="Collection progress")
        charts = [
            (axes[0, 1], performance.assign(sr=performance.sr * 100), ["sr"], "Success rate (%)"),
            (axes[1, 0], usage, ["prompt_tokens_mean_per_episode", "completion_tokens_mean_per_episode"],
             "API tokens per completed episode"),
            (axes[1, 1], usage, ["reasoning_bytes_mean_per_measured_step"], "Explanation UTF-8 bytes per step"),
        ]
        for ax, table, columns, title in charts:
            values = table.set_index("task")[columns].apply(pd.to_numeric, errors="coerce")
            if values.notna().any().any():
                values.plot.bar(ax=ax, title=title)
            else:
                ax.set_title(title)
                ax.text(.5, .5, "No measurements yet", ha="center", va="center", transform=ax.transAxes)
                ax.set_xticks(range(len(labels)), labels)
        axes[0, 1].set_ylim(0, 100)
        for ax in axes.flat:
            ax.tick_params(axis="x", rotation=25)
            ax.set_xlabel("")
        fig.tight_layout()
        return fig
