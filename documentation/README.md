# Documentation

The reports and the evidence behind them. The main [README](../README.md) at the repository root is the front door;
this folder holds everything it links to.

## Reports

| Document | File | Status |
| --- | --- | --- |
| AI System project proposal (revised, Sept 2026) | `SolarSentinel_Proposal.pdf` | _to be added_ |
| Milestone documents (system design, data pipeline, AI component, deployment and monitoring) | `milestones/` | _to be added_ |
| Final project report (IEEE conference format, 11 pages) | [`SolarSentinel_Final_Report.pdf`](SolarSentinel_Final_Report.pdf) | included |
| One-page project summary (final presentation, 1 Dec 2026) | [`SolarSentinel_one-pager.pdf`](SolarSentinel_one-pager.pdf) | included |

## Evidence

| File | What it is |
| --- | --- |
| [`final-test-preregistration.md`](final-test-preregistration.md) | The rules of the final test (2016–17 replay), written and pushed **before** any test image was scored or any test label was read. The commit that first added it (`6c6e68e`, as `docs/4-milestone5-preregistration.md`) is the evidence that the rules came first; every replay label read is logged with that commit in [`experiments/results/m5/replay_label_access.jsonl`](../experiments/results/m5/replay_label_access.jsonl). `src/solarsentinel/models/final_test.py` refuses to read replay labels unless this file is committed and unchanged. |
| [`figures/m4/`](figures/m4) | Milestone 4 experiment figures: model comparison, pad vs stretch, reliability, error gallery and error pattern. Made by `src/solarsentinel/models/m4_figures.py`. |
| [`figures/m5/`](figures/m5) | Architecture diagram (`architecture_v2.mmd` source and PNG), final-test reliability and error-gallery figures (made by `final_test.py`), and dashboard screenshots in `screens/` (made by `deploy/tools/screens.py`). |

Numbers behind the figures are in [`experiments/results/`](../experiments/results): one JSON per run, with
predictions as Parquet next to it. The final-test numbers are in
[`experiments/results/m5/m5_final_test_0101774eb973_metrics.json`](../experiments/results/m5/m5_final_test_0101774eb973_metrics.json).

## Planning documents (removed, kept in history)

During development each step was planned in a Markdown brief that I wrote with Claude and then handed to Claude Code:
the data pipeline plan, the model experiment plan, the Milestone 4 plan, the Milestone 5 plan and the walkthrough kit.
They were removed in the final cleanup so this folder only holds finished documents. They are still readable at the
last commit that had them: [`docs/` at `4ba3f3b`](https://github.com/adamajane/artificial-intelligence-systems-egn6216/tree/4ba3f3b/docs).
Code comments that cite sections such as `docs/4-milestone5-plan.md 6.2` refer to those files.
