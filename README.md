# AIC-Mem

AIC-Mem evaluates memory systems on the same questions with a shared reader. It measures answer accuracy, the change in the gold answer's log probability relative to empty evidence (bits per question), and serving cost. The evaluation also reports incremental cost per bit and each system's Shapley share of the accuracy–gain–cost space under a fixed budget.

## Try the coverage calculation

From the repository root, install the offline dependencies with Python 3.10 or later.

```sh
python -m pip install -r aic_mem/requirements.txt
```

Each row below describes one system as `[accuracy, gain, cost]`. Cost and budget must use the same units. These illustrative inputs can be run directly from the repository root.

```python
from aic_mem.reproduction.coverage_geometry import coverage_batch

systems = [[0.80, 1.20, 0.004], [0.75, 1.05, 0.002]]
allocation, volume = coverage_batch([systems], budget=0.01)
print(100 * allocation[0] / volume[0])
```

## Reproduce the QuALITY evaluation

For the archived ten-system comparison, copy `freeze.json`, `quality_per_question.csv`, `quality_reference.csv`, and `paired_reference.csv` from the reproduction archive's `HoloMem_Reproduction/reproduction/` directory into `aic_mem/reproduction/`. This source release contains the scripts only.

```sh
python aic_mem/reproduction/recompute_tables.py
```

The script checks its results against the archived reference tables and prints JSON. It uses paired resampling by article for confidence intervals. The identifier `mempool_full` denotes HoloMem in the archived records.

| Additional script under `aic_mem/` | Purpose and inputs |
| --- | --- |
| `revision_scripts/plot_budget_sensitivity.py` | Plot coverage shares across budgets using the frozen configuration and per-question CSV. |
| `revision_scripts/run_sensitivity_s_and_a.py` | Vary minimum accuracy, minimum gain, and serving cost using the same inputs. |
| `reproduction/matched_diagnostics.py` | Compare gold-label support on joint errors and matched serving costs. Copy the archive's numeric records under `reproduction/major/`, `reproduction/presubmission/`, and `reproduction/review/records/` into the corresponding paths under `aic_mem/`. |
| `revision_scripts/run_major1_open_domain_proxy_gain.py` | Estimate proxy information gain for open-ended answers using a judge model's Yes/No log probabilities. |
| `revision_scripts/run_major2_cross_reader_robustness.py` | Compare accuracy and gain across readers using A/B/C/D log probabilities. |

The two model-backed scripts additionally require `python -m pip install openai`, a JSONL input, and an OpenAI-compatible endpoint that returns the required token log probabilities. Their module docstrings describe the JSONL formats, and `--help` lists the command-line options.
