# Production trajectory collection

The teacher is `deepseek-v4-flash-0731` through immers.cloud or Hugging Face
Inference Providers (DeepInfra). The immers.cloud adapter is
`prod/trajectory_collection/immers_deepseek/`, connection/token handling is in
`prod/trajectory_collection/immers_cloud.py`, and `config.yaml` contains the single
production generation configuration. Production code belongs only inside this task.
The Hugging Face adapter is `prod/trajectory_collection/hugging_face_deepseek/`,
with routing and token loading in `prod/trajectory_collection/hugging_face.py`.

## Launch

Open `collect_trajectories.ipynb` and select `PROVIDER = "immers_cloud"` or
`PROVIDER = "hugging_face"` in the settings cell. `IJ = "11"` selects the numbered
key for that provider; the default Hugging Face file is `tokens/hugging_face_11.txt`.
Paste an HF token with **Make calls to Inference Providers** permission into that
local file and purchase inference credits on the same HF account. PRO is optional;
no separate DeepInfra account or dedicated endpoint is needed.
`run_trajectories(provider="hugging_face", ...)` also overrides the selection for one launch.

The Hugging Face request uses `https://router.huggingface.co/v1` and
`deepseek-ai/DeepSeek-V4-Flash-0731:deepinfra`. The canonical teacher name in saved
episodes remains `deepseek-v4-flash-0731`; provider information is recorded separately.

Preview Hugging Face collection without a token, writes or paid requests:

```bash
python tasks/01_zero_shot/prod/trajectory_collection/collect_trajectories.py \
  --provider hugging_face --worlds 100 --tasks place_table --dry-run
```

Remove `--dry-run` to collect. CLI `--provider immers_cloud` preserves the existing
default. Hugging Face results use `results_deepseek-v4-flash-0731_hugging_face_16k/` by
default, with their own frozen protocol; immers.cloud keeps its original results
directory and protocol. A provider cannot be switched inside an existing collection.
`--results-dir` selects another directory if needed. The existing monitor accepts
this directory through its `RESULTS_DIR` setting.

The default collectors and the main notebook's status tables check both provider
directories before scheduling work. A completed task/world/generation combination
from immers.cloud is skipped by Hugging Face, and vice versa, when the model,
generation settings (apart from the output-token budget), world pool and shared
gameplay/prompt inputs match. Completed
gameplay includes success, death and step/time limits; corrupt, interrupted or
technically failed attempts remain incomplete. By default, saved `invalid_response`
outcomes are excluded from the queue; other incomplete outcomes remain pending.
Original files are read in place and
are never copied or overwritten by the other provider. Compatible default
collections share per-trajectory reservations and recheck completion after locking,
so concurrent workers do not issue duplicate requests. Explicit custom results
directories remain independent experiments.

Set `RETRY_INVALID_RESPONSES = False` in each collection notebook to skip
previous `invalid_response` combinations (the default). Set it to `True` to
retry them on the next launch. A single invocation can override the setting:

```python
run_trajectories(..., retry_invalid_responses=False)
run_trajectories(..., retry_invalid_responses=True)
```

The CLI equivalents are `--no-retry-invalid-responses` and
`--retry-invalid-responses`. Both the dry run and the real collector report
`skipped invalid_response` separately from completed trajectories. The decision
checks compatible results from both providers and is repeated after acquiring
the trajectory reservation. This is a scheduling option: it does not alter
generation settings or invalidate an existing frozen protocol. Skipped attempts
remain visible as incomplete in the monitor and never count toward gameplay SR.

For parallel HF collection, make several copies of `collect_trajectories.ipynb`
and start each in a separate kernel. Set `PROVIDER = "hugging_face"` and the same
`IJ = "11"` in every copy; an additional account or token is unnecessary. Start
with 3–4 workers. Each worker runs a separate episode, skips existing completions
and active claims, and keeps that episode's decisions sequential. The same full
world/task selection can be used in each worker. Use `monitor_results.ipynb` with
`PROVIDER = "all"` to inspect the combined progress. Extra workers increase the
rate of spending; HF/provider rate limits may still apply.

The existing immers.cloud-only launchers are also available:

Open `immers_cloud_collect_trajectories/immers_cloud_collect_trajectories_11.ipynb`
or its `_12` counterpart. Each contains code cells for status inspection,
world/task selection and `run_trajectories`. Set its `IJ` variable to select the
account/token identifier. Copy a notebook and change only `IJ` to add another
worker, then provide the corresponding token file. Use separate kernels for
parallel notebooks. Open the monitoring notebook in
`monitor_results.ipynb` in a separate kernel.

From the project root, preview the full plan without API requests:

```bash
python tasks/01_zero_shot/prod/trajectory_collection/collect_trajectories.py \
  --worlds-file shared/worlds/data/world_seeds.json --dry-run
```

Remove `--dry-run` to start paid collection. `--worlds 100 101 104` selects
specific environment seeds; they are not indices into the pool. `--tasks`
selects task names. The order is task, world, then generation seed 0 and 1.

The notebook defaults to `dry_run=True`, `quiet=False`, `visualize=True` and
`include_thinking=False`. Its single live frame uses the shared game renderer;
step logs are appended without clearing. A render error is logged and the next
checkpoint refreshes the view. Interrupting the notebook stops its child
collector so the last checkpoint can be saved and the client closed.

## Tokens and local results

The default key file is `tokens/immers_cloud_11.txt`; `IJ="12"` selects
`tokens/immers_cloud_12.txt`. The key file must exist and contain a nonempty key
before real collection can start. A dry run does not require a key. Contents remain
local. Notebook `IJ` is resolved on every launch; a stale `TOKEN_FILE` variable
cannot silently select another key. Explicit files remain supported by
`run_trajectories(token_file=...)`, CLI `--token-file`, or adapter `token_path`.
CLI `--token-id 12` selects the numbered file directly. Keys are never included in prompts
or frozen protocols. Git ignores token values and raw results.

There is one canonical JSON file per combination:

```text
results_deepseek-v4-flash-0731/collect_iron/collect_iron_env_seed_100_gen_seed_0.json
```

Checkpoints use `cmc.trajectory.v3` and are written atomically at reset, after
each decision and on completion. They retain model messages, native thinking,
final explanation/action, actual state transitions and API usage separately.
Only genuine gameplay endings count as completed: success, decision limit,
death/lava or the environment time limit. Technical failures do not count in SR.
A restarted incomplete episode begins from its initial world and replaces only
its canonical incomplete file. Completed combinations are skipped.

The current pool has 200 worlds with enough resources and verified static access
for all five tasks, giving 2,000 combinations. Task decision limits are 50, 75,
100, 125 and 150 in catalog order. Static resource access does not guarantee
survival or completion within those budgets. All action choices in collection
come from the model; the offline world checker never overrides them.

## Recovery and reproducibility

### Current experiment: 16384 output tokens

The common `config.yaml` now sets `generation.max_tokens: 16384` and keeps
`reasoning_effort: low`. Run the collection notebooks as usual; no extra config
or result-path arguments are needed. Hugging Face writes to
`results_deepseek-v4-flash-0731_hugging_face_16k/`; immers.cloud writes to
`results_deepseek-v4-flash-0731_16k/`. The request deadline remains 180 seconds.

The previous provider directories retain their original 8192-token manifests.
Collectors check accepted outcomes across both experiments, allowing only the
output budget to differ; other generation settings and shared gameplay inputs
must match. Completed combinations are skipped, and `RETRY_INVALID_RESPONSES`
also applies to previous attempts in the original folders. Each new episode's
config and protocol record the 16384-token budget.

The default monitor includes the registered new folders and the original provider
folders. It validates each file against its own protocol and counts each
combination once. The episode table retains `max_tokens` and `experiment`, while
settings show `configured_max_tokens`, `observed_max_tokens` and the read folders.

### Request recovery

- Each individual model request has a 180-second deadline. A slow request executes
  no action; the collector saves `generation_timeout`, skips that episode and
  continues the queue. The incomplete combination can be retried on the next run.
  Provider cooldowns and retry waits are outside this deadline.
- Valid server `Retry-After` values take priority and repeat the identical request.
- Request timeouts, connection failures and unknown request exceptions wait five
  minutes and retry without changing the game state or decision seed. HTTP 429
  without a server delay first uses two one-minute retries, then five-minute retries.
- Unexpected episode/step failures wait five minutes and restart the incomplete
  combination. Request and episode retries have no attempt cap.
- Invalid final-response syntax executes no action, saves the failed episode and
  continues the queue. A later invocation retries it only with
  `retry_invalid_responses=True`; there is no immediate retry within that episode.
- User interruption is never retried. Storage, configuration and frozen-input
  integrity errors stop with diagnostics.

Generation wall-clock measurements include recovery waits. Local token totals
cannot include usage absent from failed responses or overwritten attempts;
provider billing can therefore differ.

`_protocol/manifest.json` freezes the world pool, runtime-sensitive inputs,
prompts, model code and generation settings. Changing them requires an explicit
reviewed migration or a new collection. The production-layout migration keeps
the old manifest and original accepted episode IDs. Existing trajectory bodies,
including historical `artifact_path` values, are preserved; readers use their
current canonical file paths.

Workers reserve individual task/world/generation combinations with OS-backed
locks under `_claims`. Each claim is acquired before model generation and the
result is checked again under that lock, closing the scan/start race. A busy
combination is skipped; missing/incomplete combinations may be retried after their
owner releases them. Completed files are preserved. Worker identifiers and public
token labels are recorded, never credential values. Claims remain held during
cooldowns/recovery and release on exit, interruption, timeout or process death.
Stable lock files are not deleted: their stale metadata alone does not reserve work.

The directory-wide `.collection.lock` is shared by concurrent current collectors
and exclusive for maintenance/legacy collectors. Protocol initialization uses a
separate short lock. Stop an old collector before using multiple token notebooks.
The scanner and monitor show active claims as `running`, including a worker that
has not saved its initial checkpoint yet. Live frames ignore notifications for a
superseded attempt rather than displaying another worker's replacement episode.
