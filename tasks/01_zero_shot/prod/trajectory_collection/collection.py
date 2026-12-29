"""Plan, inspect and persist the fixed zero-shot collection without changing agent actions."""

import hashlib
import json
import os
import signal
import threading
import time
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from importlib import reload
from pathlib import Path
from uuid import uuid4

from shared.config import PROJECT_ROOT, TASKS_PATH, load_experiment_config, validate_config
from shared.worlds.pool import GENERATION_SEEDS, WORLD_SEEDS_PATH, load_world_seeds

from . import token_registry
from .claims import active_claim, trajectory_claim

# Existing notebook kernels may still hold the pre-provider registry in sys.modules.
if not all(hasattr(token_registry, name) for name in ("PROVIDERS", "validate_provider")):
    reload(token_registry)

PROVIDERS = token_registry.PROVIDERS
DEFAULT_TOKEN_ID = token_registry.DEFAULT_TOKEN_ID
resolve_selection = token_registry.resolve_selection
token_path = token_registry.token_path
validate_provider = token_registry.validate_provider
validate_token_file = token_registry.validate_token_file

WORLD_SEEDS = load_world_seeds()

MODEL_NAME = "deepseek-v4-flash-0731"
STAGE_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_SUFFIX = "16k"
RESULTS_DIR = STAGE_ROOT / f"results_{MODEL_NAME}_{EXPERIMENT_SUFFIX}"
DEFAULT_TOKEN_FILE = token_path(DEFAULT_TOKEN_ID)
TASK_LIMITS = {
    "place_table": 50,
    "make_wood_pickaxe": 75,
    "collect_stone": 100,
    "make_stone_pickaxe": 125,
    "collect_iron": 150,
}
GAME_STOPS = {"success", "step_limit", "death", "lava", "environment_time_limit"}
ERROR_RETRY_DELAY = 300.0
GENERATION_REQUEST_TIMEOUT = 180.0
MODEL_OPTIONS = {"min_request_interval": 3.0, "rate_limit_retries": 2, "timeout": 180.0,
                 "error_retry_delay": ERROR_RETRY_DELAY}
RECOVERY_POLICY = {
    "invalid_response": "save_and_skip_episode",
    "server_retry_after": "wait_and_retry_same_decision",
    "request_error": "retry_same_decision_until_success_or_interrupt",
    "unexpected_episode_error": "wait_and_restart_incomplete_episode",
    "error_retry_delay_seconds": ERROR_RETRY_DELAY,
    "configuration_or_storage_error": "stop_with_diagnostics",
}
PROGRESS_PREFIX = "CMC_CHECKPOINT "
RUN_KEYS = ("task", "environment_seed", "generation_seed", "max_steps")
FROZEN_PATHS = [
    TASKS_PATH, WORLD_SEEDS_PATH, WORLD_SEEDS_PATH.with_suffix(".metadata.json"),
    *[PROJECT_ROOT / "shared" / "prompts" / "templates" / name
      for name in ("base.txt", "additional.txt")],
    *[PROJECT_ROOT / name for name in (
        "shared/prompts/builder.py", "shared/prompts/actions.py", "shared/observations.py",
        "shared/environment.py", "shared/trajectories.py",
        "tasks/01_zero_shot/prod/trajectory_collection/immers_cloud.py",
        "tasks/01_zero_shot/prod/trajectory_collection/immers_deepseek/__init__.py",
        "tasks/01_zero_shot/prod/trajectory_collection/immers_deepseek/model.py",
    )],
]


def default_results_dir(provider="immers_cloud"):
    validate_provider(provider)
    return (RESULTS_DIR if provider == "immers_cloud" else
            STAGE_ROOT / f"results_{MODEL_NAME}_{provider}_{EXPERIMENT_SUFFIX}")


def known_results_dirs():
    """Current experiment first, then the original 8192-token provider collections."""
    return [
        (provider, default_results_dir(provider)) for provider in PROVIDERS
    ] + [
        ("immers_cloud", STAGE_ROOT / f"results_{MODEL_NAME}"),
        ("hugging_face", STAGE_ROOT / f"results_{MODEL_NAME}_hugging_face"),
    ]


class CollectionIntegrityError(ValueError):
    """The saved scientific protocol or world changed during collection."""


class GenerationTimeout(BaseException):
    """Bypass adapter/SDK exception retries so collection can defer the slow episode."""

    def __init__(self, limit_seconds, elapsed_seconds):
        self.limit_seconds = limit_seconds
        self.elapsed_seconds = elapsed_seconds
        super().__init__(f"Model request exceeded {limit_seconds:g} seconds; episode deferred.")


@contextmanager
def request_deadline(seconds):
    """Interrupt a synchronous request without leaving a background request running."""
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    started = time.monotonic()

    def expired(signum, frame):
        raise GenerationTimeout(seconds, time.monotonic() - started)

    signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
        # Also reject a late response if a blocking extension delayed signal delivery.
        elapsed = time.monotonic() - started
        if elapsed > seconds:
            raise GenerationTimeout(seconds, elapsed)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0] > 0:
            remaining = max(0.001, previous_timer[0] - (time.monotonic() - started))
            signal.setitimer(signal.ITIMER_REAL, remaining, previous_timer[1])


def normalize_response_model(answer, model):
    """Accept HF's alternate namespace for the exact pinned snapshot, preserving frozen adapters."""
    metadata = getattr(model, "metadata", None) or {}
    if (metadata.get("provider") == "hugging_face" and model.name == MODEL_NAME
            and getattr(answer, "model", "").lower() == f"deepseek/{MODEL_NAME}"):
        answer.model = f"deepseek-ai/{MODEL_NAME}"
    return answer


class CollectionModel:
    """Apply request deadlines and normalize HF's exact snapshot alias before adapter validation."""

    def __init__(self, model, *, request_timeout=GENERATION_REQUEST_TIMEOUT):
        if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "SIGALRM"):
            raise CollectionIntegrityError("Collection request deadlines require a Unix main thread.")
        self._model = model
        self._request_timeout = request_timeout
        self._request_count = 0

    def __getattr__(self, name):
        return getattr(self._model, name)

    def generate(self, *args, **kwargs):
        client = getattr(self._model, "_client", None)
        if client is None:
            # Injected/test models without an SDK client still obey the same deadline.
            with request_deadline(self._request_timeout):
                return self._model.generate(*args, **kwargs)
        completions = client.chat.completions
        original = completions.create

        def limited_request(*request_args, **request_kwargs):
            self._request_count += 1
            request_id = self._request_count
            provider = (getattr(self._model, "metadata", None) or {}).get("provider", "unknown")
            print(f"API request #{request_id} | provider: {provider} | "
                  f"model: {request_kwargs.get('model', self._model.name)} | "
                  f"max_tokens: {request_kwargs.get('max_tokens')} | "
                  f"waiting for response; timeout: {self._request_timeout:g}s", flush=True)
            started = time.monotonic()
            try:
                with request_deadline(self._request_timeout):
                    answer = original(*request_args, **request_kwargs)
            except BaseException as exc:
                print(f"API request #{request_id} stopped after {time.monotonic() - started:.1f}s: "
                      f"{type(exc).__name__}", flush=True)
                raise
            print(f"API response #{request_id} received after {time.monotonic() - started:.1f}s", flush=True)
            return normalize_response_model(answer, self._model)

        completions.create = limited_request
        try:
            # The adapter's Retry-After/minimum-interval sleeps remain outside the timer.
            return self._model.generate(*args, **kwargs)
        finally:
            completions.create = original


def refresh_world_pool():
    """Read the current pool even when this module is cached in a notebook kernel."""
    global WORLD_SEEDS
    WORLD_SEEDS = load_world_seeds()
    return WORLD_SEEDS


def build_plan(worlds=None, tasks=None):
    available = refresh_world_pool()
    worlds = list(available if worlds is None else worlds)
    tasks = list(TASK_LIMITS if tasks is None else tasks)
    if not worlds or any(
        type(seed) is not int or seed not in available for seed in worlds
    ) or len(set(worlds)) != len(worlds):
        raise ValueError("Worlds must be distinct environment seeds from the fixed world pool.")
    if not tasks or any(type(task) is not str or task not in TASK_LIMITS for task in tasks) or (
        len(set(tasks)) != len(tasks)
    ):
        raise ValueError("Select distinct tasks from the five-task catalog.")
    return [
        {"task": task, "environment_seed": seed, "generation_seed": gen,
         "max_steps": TASK_LIMITS[task]}
        for task in tasks for seed in worlds for gen in GENERATION_SEEDS
    ]


def trajectory_path(results_dir, item):
    task, seed, gen = (item[name] for name in ("task", "environment_seed", "generation_seed"))
    return Path(results_dir) / task / f"{task}_env_seed_{seed}_gen_seed_{gen}.json"


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def completion_problem(episode, item, protocol_id=None, *, model_name=None):
    """Accept only finished gameplay with no failed model/runner decision anywhere."""
    if not isinstance(episode, dict) or episode.get("schema_version") != "cmc.trajectory.v3":
        return "unsupported trajectory format"
    if episode.get("model") != (MODEL_NAME if model_name is None else model_name):
        return "unexpected model"
    cfg = episode.get("config")
    if not isinstance(cfg, dict) or any(cfg.get(k) != item[k] for k in RUN_KEYS):
        return "task, seeds or decision limit do not match the plan"
    allowed_protocols = (protocol_id,) if isinstance(protocol_id, str) else protocol_id
    if allowed_protocols is not None and episode.get("collection_protocol_id") not in allowed_protocols:
        return "collection protocol does not match"
    summary, steps = episode.get("summary"), episode.get("steps")
    if episode.get("status") != "finished" or not isinstance(summary, dict):
        return "episode is not finished"
    if episode.get("run_error") or not isinstance(steps, list) or not steps:
        return "runner error or no recorded gameplay"
    if any(not isinstance(s, dict) or s.get("error") or not s.get("executed_action")
           or s.get("stop_reason") not in GAME_STOPS | {None} for s in steps):
        return "trajectory contains a failed or incomplete decision"
    reason = summary.get("stop_reason")
    if reason not in GAME_STOPS:
        return f"not a gameplay outcome: {reason}"
    if (summary.get("invalid_responses", 0) or summary.get("num_decisions") != len(steps)
            or summary.get("num_actions") != len(steps) or len(steps) > item["max_steps"]):
        return "invalid response or inconsistent decision count"
    if steps[-1].get("stop_reason") != reason:
        return "final decision and summary disagree"
    if reason == "success":
        if summary.get("success") is not True or steps[-1].get("success") is not True:
            return "success is not confirmed"
    elif summary.get("success") is not False:
        return "outcome and success flag disagree"
    if reason == "step_limit" and len(steps) != item["max_steps"]:
        return "decision limit was not reached"
    final = episode.get("final_state")
    if not isinstance(final, dict):
        return "final state is missing"
    if reason in {"death", "lava"} and not (
        isinstance(final.get("health"), (int, float)) and final["health"] <= 0
    ):
        return "death is not confirmed in the final state"
    if reason == "environment_time_limit":
        limit = episode.get("environment", {}).get("max_timesteps")
        if not isinstance(limit, int) or final.get("timestep", -1) < limit:
            return "environment time limit was not reached"
    return None


def load_manifest(results_dir):
    path = Path(results_dir) / "_protocol" / "manifest.json"
    if not path.exists():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(manifest, dict)
            or manifest.get("schema_version") != "cmc.zero_shot_collection.v1"
            or not isinstance(manifest.get("protocol"), dict)
            or manifest.get("protocol_id") != hashlib.sha256(
                json.dumps(manifest["protocol"], sort_keys=True).encode()).hexdigest()):
        raise ValueError(f"Invalid or damaged collection protocol: {path}")
    return manifest


def scan_results(results_dir=RESULTS_DIR, *, worlds=None, tasks=None):
    """Return compact statuses; never retain all trajectory bodies in memory."""
    manifest = load_manifest(results_dir)
    protocol_id = manifest_protocol_ids(manifest) if manifest else None
    model_name = manifest["protocol"]["model"] if manifest else MODEL_NAME
    entries = []
    for item in build_plan(worlds, tasks):
        path = trajectory_path(results_dir, item)
        entry = {**item, "path": str(path.resolve()), "status": "missing", "problem": None,
                 "stop_reason": None, "success": None, "token_id": None, "worker_id": None,
                 "invalid_response_seen": False}
        if path.exists():
            try:
                episode = json.loads(path.read_text(encoding="utf-8"))
                problem = completion_problem(episode, item, protocol_id, model_name=model_name)
                summary = (episode.get("summary") or {}) if isinstance(episode, dict) else {}
                entry.update(status="incomplete" if problem else "complete", problem=problem,
                             stop_reason=summary.get("stop_reason"), success=summary.get("success"))
                cfg = episode.get("config") if isinstance(episode, dict) else None
                entry["invalid_response_seen"] = bool(
                    isinstance(episode, dict) and episode.get("schema_version") == "cmc.trajectory.v3"
                    and episode.get("model") == model_name and isinstance(cfg, dict)
                    and all(cfg.get(key) == item[key] for key in RUN_KEYS)
                    and (protocol_id is None or episode.get("collection_protocol_id") in protocol_id)
                    and summary.get("stop_reason") == "invalid_response"
                )
            except (OSError, UnicodeError, ValueError, TypeError, AttributeError) as exc:
                entry.update(status="incomplete", problem=f"Unreadable trajectory: {exc}")
        owner = active_claim(results_dir, item)
        if owner is not None:
            entry.update(token_id=owner.get("token_id"), worker_id=owner.get("worker_id"))
            if entry["status"] != "complete":
                entry.update(status="running", problem="Reserved by an active collection worker.")
        entries.append(entry)
    return entries


def skip_invalid_response(entry, *, retry_invalid_responses=False):
    if type(retry_invalid_responses) is not bool:
        raise ValueError("retry_invalid_responses must be True or False.")
    return not retry_invalid_responses and entry.get("invalid_response_seen", False)


def is_pending(entry, *, retry_invalid_responses=False):
    """Scheduling policy only; a skipped invalid response remains an incomplete scientific outcome."""
    return entry["status"] in {"missing", "incomplete"} and not skip_invalid_response(
        entry, retry_invalid_responses=retry_invalid_responses,
    )


def compatible_collection_dirs(results_dir, *, provider, config=None):
    """Reuse accepted outcomes across providers and token budgets for the same gameplay inputs."""
    validate_provider(provider)
    own_path = Path(results_dir).resolve()
    if own_path not in {path.resolve() for _, path in known_results_dirs()}:
        return []  # Explicit experimental directories remain independent.
    target = load_manifest(results_dir)
    target_protocol = target["protocol"] if target else protocol_payload(
        load_experiment_config() if config is None else config, provider=provider,
    )
    fields = ("settings", "task_limits", "model", "generation_seeds", "world_seeds")

    def gameplay(protocol):
        settings = {**protocol.get("settings", {})}
        generation = {**settings.get("generation", {})}
        generation.pop("max_tokens", None)
        settings["generation"] = generation
        return {**{key: protocol.get(key) for key in fields}, "settings": settings, "inputs": {
            key: value for key, value in protocol["inputs"].items() if key.startswith("shared/")
        }}

    directories = []
    visited = {own_path}
    for other, directory in known_results_dirs():
        if directory.resolve() in visited:
            continue
        visited.add(directory.resolve())
        manifest = load_manifest(directory)
        if manifest and gameplay(manifest["protocol"]) == gameplay(target_protocol):
            directories.append(directory)
        elif (manifest is None and directory == default_results_dir(other) and directory.is_dir()
              and not any(directory.glob("*/*.json"))):
            # Make the registered new experiment visible before its first checkpoint.
            directories.append(directory)
    return directories


def scan_collection_results(results_dir=None, *, provider="immers_cloud", worlds=None, tasks=None,
                            config=None):
    """Combine ready/busy outcomes across providers without copying or changing their files."""
    results_dir = default_results_dir(provider) if results_dir is None else Path(results_dir)
    worlds = None if worlds is None else list(worlds)
    tasks = None if tasks is None else list(tasks)
    entries = scan_results(results_dir, worlds=worlds, tasks=tasks)
    for directory in compatible_collection_dirs(results_dir, provider=provider, config=config):
        other_entries = scan_results(directory, worlds=worlds, tasks=tasks)
        for index, other in enumerate(other_entries):
            # A valid completed outcome takes priority over an incomplete attempt or active claim.
            current = entries[index]
            invalid_seen = current["invalid_response_seen"] or other["invalid_response_seen"]
            if current["status"] != "complete" and (other["status"] == "complete" or (
                other["status"] == "running" and current["status"] != "running"
            )):
                entries[index] = {**other, "source_results_dir": str(directory.resolve())}
            entries[index]["invalid_response_seen"] = invalid_seen
    return entries


@contextmanager
def collection_claim(results_dir, item, worker, *, provider, config):
    """Hold both providers' claims so existing immers.cloud workers also see HF work as busy."""
    directories = [Path(results_dir), *compatible_collection_dirs(
        results_dir, provider=provider, config=config,
    )]
    with ExitStack() as stack:
        for directory in sorted(set(p.resolve() for p in directories)):
            if stack.enter_context(trajectory_claim(directory, item, worker)) is None:
                yield None
                return
        yield worker


def manifest_protocol_ids(manifest):
    """Include audited protocol migrations while validating each episode's task and seed."""
    return (manifest["protocol_id"], *manifest.get("accepted_protocol_ids", []))


def protocol_payload(config, *, provider="immers_cloud"):
    validate_provider(provider)
    config = validate_config(config)
    settings = {k: v for k, v in config.items()
                if k not in {"task", "environment_seed", "generation_seed", "max_steps"}}
    paths = FROZEN_PATHS
    if provider == "hugging_face":
        # Keep the existing immers.cloud payload byte-for-byte compatible.
        paths = [p for p in paths if "immers_deepseek" not in p.parts]
        paths = [*paths, *[Path(__file__).parent / name for name in (
            "hugging_face.py", "hugging_face_deepseek/__init__.py", "hugging_face_deepseek/model.py",
        )]]
    payload = {
        "settings": settings, "task_limits": TASK_LIMITS, "model": MODEL_NAME,
        "model_options": MODEL_OPTIONS, "generation_seeds": list(GENERATION_SEEDS),
        "recovery_policy": RECOVERY_POLICY,
        "world_seeds": list(refresh_world_pool()),
        "inputs": {str(p.relative_to(PROJECT_ROOT)): p.read_text(encoding="utf-8")
                   for p in paths},
    }
    if provider == "hugging_face":
        from .hugging_face import API_MODEL_NAME, BASE_URL
        payload["provider"] = provider
        payload["api_model"] = API_MODEL_NAME
        payload["base_url"] = BASE_URL
    return payload


def prepare_protocol(config, results_dir, *, provider="immers_cloud"):
    payload = protocol_payload(config, provider=provider)
    protocol_id = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    manifest = load_manifest(results_dir)
    if manifest is not None:
        if manifest.get("protocol_id") != protocol_id or manifest.get("protocol") != payload:
            raise ValueError("Collection inputs changed (including provider). Use the original provider and frozen "
                             "prompt/settings/worlds, or select a new results directory.")
        return manifest
    if any(Path(results_dir).glob("*/*.json")):
        raise ValueError("Existing trajectories have no frozen protocol; use an empty results directory.")
    manifest = {"schema_version": "cmc.zero_shot_collection.v1", "protocol_id": protocol_id,
                "created_at": datetime.now(timezone.utc).isoformat(), "protocol": payload}
    atomic_json(Path(results_dir) / "_protocol" / "manifest.json", manifest)
    return manifest


def verify_frozen_files(manifest):
    for name, content in manifest["protocol"]["inputs"].items():
        if (PROJECT_ROOT / name).read_text(encoding="utf-8") != content:
            raise CollectionIntegrityError(f"Frozen collection input changed during execution: {name}")


def collect(config, worlds, *, tasks=None, results_dir=None, provider="immers_cloud",
            model_factory=None, episode_runner=None, environment_factory=None,
            runtime_reader=None, verbose=True, on_checkpoint=None, token_file=None, token_id=None,
            retry_invalid_responses=False):
    """Allow parallel workers while reserving each trajectory and protecting maintenance."""
    import fcntl

    worlds = list(worlds)
    build_plan(worlds, tasks)
    config = validate_config(config)
    if type(retry_invalid_responses) is not bool:
        raise ValueError("retry_invalid_responses must be True or False.")
    token_id, token_file = resolve_selection(token_id=token_id, token_file=token_file, provider=provider)
    if model_factory is None:
        validate_token_file(token_file)
    results_dir = Path(default_results_dir(provider) if results_dir is None else results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    with (results_dir / ".collection.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("An exclusive maintenance operation or legacy collector is using this results directory.") from exc
        return _collect(
            config, worlds, tasks=tasks, results_dir=results_dir, model_factory=model_factory,
            episode_runner=episode_runner, environment_factory=environment_factory,
            runtime_reader=runtime_reader, verbose=verbose, on_checkpoint=on_checkpoint,
            token_file=token_file, token_id=token_id, provider=provider,
            retry_invalid_responses=retry_invalid_responses,
        )


def wait_before_episode_retry(error):
    """Wait in interruptible chunks before restarting an incomplete episode."""
    retry_at = datetime.fromtimestamp(time.time() + ERROR_RETRY_DELAY, timezone.utc)
    print(f"Episode recovery: {error}. Retrying this episode from its initial world "
          f"after {ERROR_RETRY_DELAY:.0f} seconds, at {retry_at.isoformat()}.", flush=True)
    deadline = time.monotonic() + ERROR_RETRY_DELAY
    while (remaining := deadline - time.monotonic()) > 0:
        print(f"Episode cooldown: {remaining:.0f} seconds remaining.", flush=True)
        time.sleep(min(remaining, 30.0))


def _collect(config, worlds, *, tasks, results_dir, model_factory, episode_runner,
             environment_factory, runtime_reader, verbose, on_checkpoint, token_file, token_id, provider,
             retry_invalid_responses):
    """Run missing outcomes with request and episode recovery, preserving valid gameplay."""
    import fcntl

    protocol_dir = Path(results_dir) / "_protocol"
    protocol_dir.mkdir(parents=True, exist_ok=True)
    with (protocol_dir / ".initialize.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = prepare_protocol(config, results_dir, provider=provider)
    print(f"Provider: {provider} | model: {MODEL_NAME} | results: {Path(results_dir).resolve()}", flush=True)
    entries = scan_collection_results(results_dir, provider=provider, worlds=worlds, tasks=tasks,
                                      config=config)
    pending = [e for e in entries if is_pending(e, retry_invalid_responses=retry_invalid_responses)]
    busy = sum(e["status"] == "running" for e in entries)
    complete = sum(e["status"] == "complete" for e in entries)
    skipped_invalid = sum(e["status"] in {"missing", "incomplete"} and skip_invalid_response(
        e, retry_invalid_responses=retry_invalid_responses,
    ) for e in entries)
    print(f"Selected: {len(entries)} | complete: {complete} "
          f"| running: {busy} | skipped invalid_response: {skipped_invalid} | available: {len(pending)}",
          flush=True)
    if not pending:
        return 0
    # Heavy environment and provider imports are unnecessary for scanning and dry runs.
    if environment_factory is None:
        from shared.environment import create_environment
        environment_factory = create_environment
    if episode_runner is None:
        from shared.trajectories import run_episode
        episode_runner = run_episode
    if runtime_reader is None:
        from shared.worlds.selection import runtime_metadata
        runtime_reader = runtime_metadata
    if model_factory is None:
        from importlib import import_module
        module, name = {
            "immers_cloud": ("immers_deepseek", "ImmersDeepSeek"),
            "hugging_face": ("hugging_face_deepseek", "HuggingFaceDeepSeek"),
        }[provider]
        model_factory = getattr(import_module(f"tasks.01_zero_shot.prod.trajectory_collection.{module}"), name)
    env = environment_factory()
    params = env.default_params
    selection = json.loads(manifest["protocol"]["inputs"][str(
        WORLD_SEEDS_PATH.with_suffix(".metadata.json").relative_to(PROJECT_ROOT))])
    if runtime_reader(env, params) != selection["runtime"]:
        raise ValueError("Environment runtime differs from the fixed world selection.")
    maps = {w["environment_seed"]: w["map_sha256"] for w in selection["worlds"]}
    worker = {"worker_id": uuid4().hex, "token_id": token_id, "provider": provider, "pid": os.getpid(),
              "retry_invalid_responses": retry_invalid_responses,
              "started_at": datetime.now(timezone.utc).isoformat(),
              "coordination": "per_trajectory_flock"}
    print(f"Worker: {worker['worker_id'][:12]} | token ij: {token_id or 'custom'}", flush=True)
    model = None
    try:
        model_kwargs = {**MODEL_OPTIONS}
        if token_file is not None:
            model_kwargs["token_path"] = Path(token_file)
        model = model_factory(**model_kwargs)
        if model.name != MODEL_NAME:
            raise ValueError(f"This collection requires {MODEL_NAME}.")
        guarded_model = CollectionModel(model)
        for index, item in enumerate(pending, 1):
            with collection_claim(results_dir, item, worker, provider=provider, config=config) as reservation:
                if reservation is None:
                    print(f"Reserved by another worker; skipping {trajectory_path(results_dir, item).name}",
                          flush=True)
                    continue
                # Recheck after locking: another worker may have finished since the initial scan.
                existing = next(entry for entry in scan_collection_results(
                    results_dir, provider=provider, worlds=[item["environment_seed"]],
                    tasks=[item["task"]], config=config,
                ) if entry["generation_seed"] == item["generation_seed"])
                if existing["status"] == "complete":
                    print(f"Already complete; skipping {Path(existing['path']).name}", flush=True)
                    continue
                if skip_invalid_response(existing, retry_invalid_responses=retry_invalid_responses):
                    print(f"Previous invalid_response; skipping {Path(existing['path']).name}", flush=True)
                    continue
                verify_frozen_files(manifest)
                current = None
                path = trajectory_path(results_dir, item)
                print(f"Episode {index}/{len(pending)} | {path.name}", flush=True)

                def checkpoint(episode):
                    nonlocal current
                    current = episode
                    verify_frozen_files(manifest)
                    encoded = json.dumps(episode["initial_state"]["map"], separators=(",", ":")).encode()
                    if hashlib.sha256(encoded).hexdigest() != maps[item["environment_seed"]]:
                        raise CollectionIntegrityError("Initial map differs from the fixed world selection.")
                    episode["collection_protocol_id"] = manifest["protocol_id"]
                    episode["artifact_path"] = str(path.resolve())
                    episode["collection_worker"] = dict(worker)
                    episode["collection_limits"] = {
                        "generation_request_timeout_seconds": GENERATION_REQUEST_TIMEOUT,
                        "timeout_scope": "provider_request_excluding_cooldowns",
                    }
                    atomic_json(path, episode)
                    if on_checkpoint is not None:
                        on_checkpoint({
                            "path": str(path.resolve()), "decisions": len(episode["steps"]),
                            "status": episode["status"],
                            "episode_id": episode.get("episode_id"),
                            "worker_id": worker["worker_id"], "token_id": token_id,
                        })

                while True:
                    current = None
                    verify_frozen_files(manifest)
                    episode_started = time.monotonic()
                    try:
                        episode, _ = episode_runner(
                            {**config, **{k: item[k] for k in RUN_KEYS}}, guarded_model,
                            env=env, params=params, experiment_id=manifest["protocol_id"],
                            episode_index=index, episode_count=len(pending), verbose=verbose,
                            on_update=checkpoint,
                        )
                    except GenerationTimeout as exc:
                        if current is not None:
                            from shared.trajectories import episode_summary

                            steps = current["steps"]
                            current.update(
                                status="finished", finished_at=datetime.now(timezone.utc).isoformat(),
                                elapsed_seconds=time.monotonic() - episode_started,
                                final_state=steps[-1]["state_after"] if steps else current["initial_state"],
                                summary=episode_summary(steps, False, "generation_timeout"),
                                run_error={"kind": "generation_timeout", "message": str(exc),
                                           "decision_index": len(steps) + 1,
                                           "limit_seconds": exc.limit_seconds,
                                           "request_seconds": exc.elapsed_seconds},
                            )
                            current["summary"].update(terminated=False, truncated=True)
                            checkpoint(current)
                        print(f"Episode skipped after generation_timeout ({exc.limit_seconds:g}s). "
                              f"No action was executed for the timed-out decision. "
                              f"Continuing the queue; this combination remains pending. File: {path}", flush=True)
                        break
                    except (KeyboardInterrupt, Exception) as exc:
                        if current is not None:
                            current.update(status="finished", finished_at=datetime.now(timezone.utc).isoformat(),
                                           run_error={"kind": "interrupted" if isinstance(exc, KeyboardInterrupt)
                                                      else "runner_error", "message": f"{type(exc).__name__}: {exc}"})
                            atomic_json(path, current)
                        if isinstance(exc, KeyboardInterrupt):
                            print("Interrupted; restart the collection to retry the unfinished episode.", flush=True)
                            return 130
                        if isinstance(exc, (OSError, CollectionIntegrityError)):
                            # Configuration, world-integrity and storage failures need correction.
                            raise
                        wait_before_episode_retry(f"{type(exc).__name__}: {exc}")
                        continue
                    problem = completion_problem(episode, item, manifest["protocol_id"])
                    reason = episode["summary"]["stop_reason"]
                    print(f"Outcome: {reason} | accepted: {problem is None}", flush=True)
                    if problem is None:
                        break
                    if episode["steps"] and episode["steps"][-1].get("error"):
                        print("Last error:", episode["steps"][-1]["error"], flush=True)
                    if reason == "invalid_response":
                        print(f"Episode skipped after invalid_response; continuing the queue. "
                              f"Retry on a future run: {retry_invalid_responses}. File: {path}", flush=True)
                        break
                    if reason == "interrupted":
                        print(f"Collection interrupted. This combination remains pending. File: {path}", flush=True)
                        return 130
                    wait_before_episode_retry(problem)
    finally:
        if model is not None:
            model.close()
    return 0
