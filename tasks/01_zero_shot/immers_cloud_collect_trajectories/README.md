# Numbered immers.cloud collection notebooks

`immers_cloud_collect_trajectories_11.ipynb` uses account 1 / token 1.
`immers_cloud_collect_trajectories_12.ipynb` uses account 1 / token 2.
Both write to the existing shared `../results_deepseek-v4-flash-0731` directory.

Insert the second API key into `../tokens/immers_cloud_12.txt` before starting
real collection. Each notebook checks its key file without printing the value.
Use separate Jupyter kernels to run notebooks in parallel. Stop any legacy
collector first; it reserves the whole results directory exclusively.

For another token, copy either notebook, optionally rename it to match the label,
set `IJ` in its selection cell, and create `../tokens/immers_cloud_<IJ>.txt`.
The notebook filename does not select the credential: the current `IJ` variable does.
Task/world selection and live visualization work as before. A dry run is safe
without a key and lists only available, unfinished combinations.

Active reservations are per task, environment seed and generation seed, regardless
of token label. Existing completed outcomes are skipped. Crashed workers do not
leave permanent reservations; interrupted/incomplete work can be taken on a later
launch. The central monitoring notebook remains at `../monitor_results.ipynb`.
