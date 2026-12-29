# Collection analysis

The monitor reads compatible checkpoints from both
`tasks/01_zero_shot/results_deepseek-v4-flash-0731` and
`tasks/01_zero_shot/results_deepseek-v4-flash-0731_hugging_face`, plus the new
`results_deepseek-v4-flash-0731_16k` and
`results_deepseek-v4-flash-0731_hugging_face_16k` experiment folders. It never calls the
model, changes trajectories or starts collection.

The notebook defaults to `PROVIDER = "all"`. Set `"immers_cloud"` or
`"hugging_face"` for one provider only, then rerun its settings cell. Each source
is validated against its own manifest; only collections with matching gameplay
settings and shared inputs are combined; the 8192/16384 output budget may differ.
Each episode row records its `max_tokens` and source `experiment`. Settings show
the configured budget and observed budgets across the loaded manifests. Each task/world/generation combination
is counted once, with complete outcomes preferred over unfinished attempts. If
both providers have completed it, the primary directory wins. The performance
table includes `completed_immers_cloud` and `completed_hugging_face` columns.
The notebook also lists accepted successful trajectories with `successful_runs()`;
`successful_runs("collect_stone")` filters that list by task. Its separate problem
table intentionally contains only running, incomplete or incompatible attempts.
`refresh()` and `show_dashboard()` reload changed monitoring code or provider
selection automatically while retaining the incremental cache on ordinary refreshes.
Active HF checkpoints take priority over the shared reservation's placeholder in
the immers.cloud directory. Cached statistics refresh independently for both folders.

In Python, `CollectionMonitor()` combines the default compatible collections;
`CollectionMonitor(path, include_other_providers=False)` reads a single directory.
Explicit custom directories remain independent. The command-line scanner below
reads only its selected directory (`--results-dir` can select the HF directory).

From the project root:

```bash
python tasks/01_zero_shot/prod/collection_analysis/scan_results.py
python tasks/01_zero_shot/prod/collection_analysis/scan_results.py --show-missing
python tasks/01_zero_shot/prod/collection_analysis/scan_results.py --worlds 100 101 --tasks collect_iron --json
```

Open `tasks/01_zero_shot/monitor_results.ipynb` in a kernel separate from collection. `show_dashboard()`
refreshes once; `watch(interval=15)` refreshes until interrupted. The default
full-pool monitor reloads the current world list; explicitly selected subsets
remain selected. The cache updates replaced/deleted checkpoints incrementally.

The dashboard reports completion coverage, SR, outcomes, observed API token
usage, generation latency and reasoning/action measurements by task. SR uses
only accepted gameplay outcomes. Missing measurements remain null; API completion
already includes native thinking. Retained-record usage can include incomplete
attempts but cannot recover usage from overwritten or unreported requests.
