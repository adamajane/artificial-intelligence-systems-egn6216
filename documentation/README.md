# Documentation

The reports and the evidence behind them. The main [README](../README.md) at the repository root is the front door;
this folder holds everything it links to.

## Reports

| Document | File |
| --- | --- |
| Project proposal, original (31 Aug 2026) | [`proposal/project-proposal-original.pdf`](proposal/project-proposal-original.pdf) |
| Project proposal, revised after instructor feedback (14 Sept 2026) | [`proposal/project-proposal-revised.pdf`](proposal/project-proposal-revised.pdf) |
| Milestone 2: system design blueprint and project plan | [`milestones/Milestone2_Project_Plan_SolarSentinel.pdf`](milestones/Milestone2_Project_Plan_SolarSentinel.pdf) |
| Milestone 3: data collection, pipeline and management | [`milestones/Milestone3_Data_Collection_SolarSentinel.pdf`](milestones/Milestone3_Data_Collection_SolarSentinel.pdf) |
| Milestone 4: AI component and experimentation | [`milestones/Milestone4_AI_Component_and_Experimentation_SolarSentinel.pdf`](milestones/Milestone4_AI_Component_and_Experimentation_SolarSentinel.pdf) |
| Milestones 5 and 6: deployment, testing and monitoring (final working document, 23 Nov 2026) | [`milestones/Milestones_5_6_Final_Working_Document_SolarSentinel.pdf`](milestones/Milestones_5_6_Final_Working_Document_SolarSentinel.pdf) |
| Final project report (IEEE conference format, 11 pages) | [`SolarSentinel_Final_Report.pdf`](SolarSentinel_Final_Report.pdf) |
| One-page project summary (final presentation, 1 Dec 2026) | [`SolarSentinel_one-pager.pdf`](SolarSentinel_one-pager.pdf) |

Each milestone document builds on the previous one (the course used one master template, updated at every
milestone), so the latest one holds the full system description.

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
