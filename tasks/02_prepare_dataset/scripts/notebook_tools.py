"""Small helpers used by the stage 02 control notebook."""
from pathlib import Path
import pandas as pd
from . import preparation


class PreparationTools:
    def __init__(self, source_dir, output_dir, worlds, tasks):
        self.source_dir = source_dir
        self.output_dir = output_dir
        self.worlds = worlds
        self.tasks = tasks

    def conversion_status(self, worlds=None, tasks=None):
        return pd.DataFrame.from_records(preparation.scan_preparation(
            self.source_dir, self.output_dir,
            worlds=self.worlds if worlds is None else worlds,
            tasks=self.tasks if tasks is None else tasks,
        ))


    def conversion_summary(self, worlds=None, tasks=None):
        table = self.conversion_status(worlds, tasks)
        summary = (
            table.groupby(["task", "status"], sort=False).size()
            .unstack(fill_value=0)
            .reindex(columns=preparation.STATUSES, fill_value=0)
        )
        summary["total"] = summary.sum(axis=1)
        return summary.rename_axis(columns=None).reset_index()


    def pending_trajectories(self, worlds=None, tasks=None):
        table = self.conversion_status(worlds, tasks)
        return table.loc[table["status"] == "pending", [
            "task", "environment_seed", "generation_seed", "success", "stop_reason",
            "num_examples", "source_path", "output_path",
        ]].reset_index(drop=True)


    def excluded_trajectories(self, worlds=None, tasks=None):
        """Show rejected source trajectories; no valid prefix is converted from them."""
        table = self.conversion_status(worlds, tasks)
        rejected = ~table["status"].isin(["converted", "pending", "source_missing"])
        rejected |= (table["status"] == "source_missing") & table["output_exists"]
        return table.loc[rejected, [
            "task", "environment_seed", "generation_seed", "status", "stop_reason",
            "problem", "source_path", "output_exists",
        ]].reset_index(drop=True)


    def outcome_summary(self, table=None):
        """Account for every planned trajectory, including rejected and missing files."""
        table = self.conversion_status() if table is None else table
        reasons = table["stop_reason"].fillna("unknown").where(table["status"] != "source_missing", "no_source")
        order = list(dict.fromkeys([
            "success", "death", "lava", "step_limit", "environment_time_limit",
            "invalid_response", "generation_timeout", "interrupted", "no_source", *reasons,
        ]))
        rows = []
        for reason in order:
            group = table.loc[reasons == reason]
            accepted = group["status"].isin(["converted", "pending"])
            missing = group["status"] == "source_missing"
            rows.append(dict(stop_reason=reason, trajectories=len(group),
                worlds=group["environment_seed"].nunique(),
                converted=int(group["status"].eq("converted").sum()),
                pending=int(group["status"].eq("pending").sum()),
                excluded=int((~accepted & ~missing).sum()),
                excluded_existing_files=int((~accepted & group["output_exists"]).sum())))
        return pd.DataFrame(rows)


    def check_outcomes(self, table=None):
        table = self.conversion_status() if table is None else table
        accepted = table["status"].isin(["converted", "pending"])
        successful = table["success"].eq(True) & table["stop_reason"].eq("success")
        failed_game = table["stop_reason"].isin(["death", "lava", "step_limit", "environment_time_limit"])
        technical = table["stop_reason"].isin(["invalid_response", "generation_timeout", "interrupted", "runner_error"])
        checks = pd.DataFrame([
            dict(check="Приняты только успешные траектории", passed=not (accepted & ~successful).any()),
            dict(check="Смерть, лава и лимиты исключены", passed=not (accepted & failed_game).any()),
            dict(check="Технические сбои исключены", passed=not (accepted & technical).any()),
        ])
        if not checks["passed"].all():
            raise ValueError("Нарушен фильтр успешных траекторий: " + "; ".join(checks.loc[~checks["passed"], "check"]))
        return checks


    def convert_new(self, worlds=None, tasks=None, *, dry_run=False):
        table = pd.DataFrame.from_records(preparation.convert_new(
            self.source_dir, self.output_dir,
            worlds=self.worlds if worlds is None else worlds,
            tasks=self.tasks if tasks is None else tasks,
            dry_run=dry_run,
        ))
        print(f"Added: {int(table['converted_now'].sum())} | "
              f"Converted: {int((table['status'] == 'converted').sum())} | "
              f"Pending: {int((table['status'] == 'pending').sum())}")
        return table.loc[(table["status"] != "source_missing") | table["output_exists"], [
            "task", "environment_seed", "generation_seed", "status", "num_examples",
            "converted_now", "problem", "output_path",
        ]].reset_index(drop=True)


    def preview_example(self, task=None, environment_seed=None, generation_seed=None, decision_index=1):
        table = self.conversion_status()
        table = table.loc[table["status"] == "converted"]
        for column, value in (("task", task), ("environment_seed", environment_seed),
                              ("generation_seed", generation_seed)):
            if value is not None:
                table = table.loc[table[column] == value]
        if table.empty:
            raise ValueError("No matching converted trajectory. Run self.convert_new() first.")
        import json
        document = json.loads(Path(table.iloc[0]["output_path"]).read_text(encoding="utf-8"))
        return next(example for example in document["examples"]
                    if example["decision_index"] == decision_index)
