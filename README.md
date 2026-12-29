# dynamic-chunking-for-text-agents

**Fixed Tokenization vs. Dynamic Chunking: A Case Study in Text-Based Decision Making**

This research project compares GPT-2 with fixed tokenization and H-Net with dynamic chunking in text-based decision-making tasks in CrafText.

## Project structure

- `shared/` — shared environment and agent utilities.
- `tasks/01_zero_shot/` — teacher trajectory collection and analysis.
- `tasks/02_prepare_dataset/` — dataset preparation.
- `tasks/03_train_gpt2/` — GPT-2 training and evaluation.
- `tasks/04_train_hnet/` — H-Net training and evaluation.
- `tasks/05_train_hnet_gpt/` — additional hybrid-model experiments, not part of the final comparison.
- `scripts/` — auxiliary scripts.
- `tests/` — tests.
- `report/` — research report and presentation, with LaTeX sources.

Raw trajectories, prepared datasets, model checkpoints, generated run artifacts, local environments, and credentials are kept outside Git. Project- and task-specific Python dependencies are listed in the corresponding `requirements.txt` files.
