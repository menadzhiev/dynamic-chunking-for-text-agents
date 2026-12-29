"""Notebook tables and plots; no training or evaluation is started here."""

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display


def show_data(session):
    sources = pd.DataFrame(session.sources)
    display(sources.groupby(["model", "task"], sort=False).agg(
        trajectories=("path", "size"), examples=("examples", "sum")))
    display(pd.DataFrame([{"split": name, "worlds": len(session.world_split[name]),
                           "examples": len(rows)} for name, rows in session.partitions.items()]))
    print("Review statuses:", sorted(set(sources["review_status"])))
    print("Input format:", session.settings["input_format"])
    example = session.partitions["train"][0]
    print(f"EXAMPLE: {example['id']}\n\nX — PROMPT:\n{example['prompt']}"
          f"\nY — TEACHER ANSWER:\n{example['completion']}")


def show_tokens(session, *, visible_tokens=80):
    lengths = pd.DataFrame(session.token_statistics)
    display(lengths.groupby("split").agg(
        examples=("id", "size"), mean_tokens=("total_tokens", "mean"),
        max_tokens=("total_tokens", "max"), answer_tokens=("target_tokens", "sum")))
    example = session.partitions["train"][0]
    tokens = session.tokenizer.encode(example["prompt"])
    print("Vocabulary:", session.tokenizer.get_vocab_size())
    print(f"First {visible_tokens} prompt tokens; full sequence is kept:")
    display(pd.DataFrame({"token": tokens.tokens[:visible_tokens],
                          "id": tokens.ids[:visible_tokens]}))
    row = session.encoded["train"][0]
    print("Sequence: BOS + prompt + answer + EOS")
    print(f"Input tokens excluded from loss: {row['prompt_tokens']}; "
          f"supervised answer/EOS tokens: {row['target_tokens']}")
    print("SUPERVISED TEXT:\n" + session.tokenizer.decode(
        [label for label in row["labels"] if label != -100], skip_special_tokens=False))
    fig, axis = plt.subplots(figsize=(9, 3))
    for name, rows in lengths.groupby("split"):
        axis.hist(rows["total_tokens"], bins=30, alpha=0.4, label=name)
    axis.axvline(session.model_config["n_positions"], color="red", linestyle="--", label="context")
    axis.set(xlabel="Tokens per example", ylabel="Examples", title="Input and answer lengths")
    axis.legend()
    fig.tight_layout()
    fig.savefig(session.run_dir / "token_lengths.png", dpi=150)
    display(fig)
    plt.close(fig)


def plot_training(history, epochs, *, output_path=None):
    history, epochs = pd.DataFrame(history), pd.DataFrame(epochs)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["step"], history["loss"], alpha=0.3, label="batch")
    axes[0].plot(history["step"], history["loss"].rolling(20, min_periods=1).mean(), label="mean, 20")
    axes[0].set(xlabel="Weight updates", ylabel="Answer loss", title="Training")
    axes[0].legend()
    axes[1].plot(epochs["epoch"], epochs["train_loss"], marker="o", label="train")
    axes[1].plot(epochs["epoch"], epochs["validation_loss"], marker="o", label="validation")
    axes[1].set(xlabel="Epoch", ylabel="Answer loss", title="World-disjoint validation")
    axes[1].legend()
    fig.tight_layout()
    if output_path is not None:
        fig.savefig(output_path, dpi=150)
    return fig


class TrainingProgress:
    def __init__(self, run_dir):
        self.run_dir = run_dir
        self.epochs = []
        self.handle = None

    def __call__(self, metrics, history):
        self.epochs.append(dict(metrics))
        fig = plot_training(history, self.epochs, output_path=self.run_dir / "learning_curves.png")
        if self.handle is None:
            self.handle = display(fig, display_id=True)
        else:
            self.handle.update(fig)
        plt.close(fig)


def show_online_results(session):
    episodes = pd.DataFrame(session.online_rows)
    display(episodes)
    table = episodes.groupby("task", sort=False).agg(
        episodes=("success", "size"), successes=("success", "sum"),
        success_rate=("success", "mean"), mean_actions=("actions", "mean"),
        mean_seconds=("seconds", "mean"))
    display(table)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(table.index, table["success_rate"])
    split = session.settings.get("evaluation_split", "test")
    axes[0].set(ylim=(0, 1), ylabel="Success rate", title=f"Gameplay: {split.upper()} worlds")
    axes[1].bar(table.index, table["mean_actions"])
    axes[1].set(ylabel="Actions", title="Mean episode length")
    for axis in axes:
        axis.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(session.run_dir / "gameplay_metrics.png", dpi=150)
    display(fig)
    plt.close(fig)
