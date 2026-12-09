# SolarSentinel

**Which active regions on the Sun are likely to produce a strong flare in the next 24 hours?**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adamajane/artificial-intelligence-systems-egn6216/blob/main/playground.ipynb)

Final project for the UF course EGN 6216 Artificial Intelligence Systems (Fall 2026), built solo by Adam Ajane.
A research prototype, not an official forecast: for decisions, use the
[NOAA Space Weather Prediction Center](https://www.swpc.noaa.gov/).

**Contents:**
[1. Overview](#1-project-overview) ·
[2. Repository contents](#2-repository-contents) ·
[3. Running the system](#3-system-entry-point-running-the-system) ·
[4. Video](#4-video-demonstration) ·
[5. Deployment](#5-deployment-strategy) ·
[6. Monitoring](#6-monitoring-and-metrics) ·
[7. Documentation](#7-project-documentation) ·
[8. Version control](#8-version-control-practices) ·
[9. Not applicable](#9-not-applicable-and-why) ·
[Data](#data-sources-licenses-and-how-the-dataset-is-built)

---

## 1. Project overview

A strong solar flare (class M1.0 or above on the GOES X-ray scale) can disturb radio links and GPS within minutes.
Large operators have space-weather staff who watch for this. **Smaller satellite-operations teams usually do not**,
and they need a simpler answer: *which region on the Sun should I keep an eye on before risky work, such as a
firmware upload?*

SolarSentinel gives that answer. Every 6 hours it takes the newest magnetic-field image of each active region from
NASA's Solar Dynamics Observatory (SDO/HMI SHARP magnetograms), scores it with a fine-tuned ResNet-18 image
classifier, and ranks the regions by flare risk. A region above a fixed threshold gets an **ALERT**. The operator
decides what to do with it.

The system replays real 2015–2017 data through a deployed stack: a scoring API, a replay driver, a prediction store,
a dashboard for the operator, and Prometheus and Grafana for monitoring. It all starts with one Docker command and
needs no GPU and no credentials.

**Results on the held-out 2016–17 test** (run once, under rules committed before the test;
[`documentation/final-test-preregistration.md`](documentation/final-test-preregistration.md)):

| | SolarSentinel | "Flared in the last 24 h" baseline |
| --- | --- | --- |
| TSS, clean subset (2,150 snapshots, 53 followed by a flare, 7 flaring regions) | **0.71** [0.36, 0.90] | 0.37 |
| TSS, all records (5,101 snapshots, 74 followed by a flare, 13 flaring regions) | **0.66** [0.42, 0.82] | 0.31 |

TSS (True Skill Statistic) is the share of flares caught minus the share of quiet cases falsely alerted; 0 is no
skill, 1 is perfect. Brackets are 95% bootstrap intervals over regions. The probability check failed (flares were
rarer in 2016–17 than in training, so the probabilities ran high), so the dashboard runs in **ranking mode**: it shows
the order and the ALERTs, not the percentages. The model's main weakness is small regions. Source:
[`experiments/results/m5/m5_final_test_0101774eb973_metrics.json`](experiments/results/m5/m5_final_test_0101774eb973_metrics.json).

## 2. Repository contents

| Path | What it holds |
| --- | --- |
| [`compose.yaml`](compose.yaml) | **The entry point.** Starts the five containers of the deployed system |
| [`src/solarsentinel/`](src/solarsentinel) | The Python package |
| ├─ [`serve/`](src/solarsentinel/serve) | The deployed system: scorer API (`api.py`), replay driver and monitor (`driver.py`), prediction store (`store.py`), dashboard (`dashboard.py`, `upload.py`), data fetcher (`fetch.py`) |
| ├─ [`models/`](src/solarsentinel/models) | Training, calibration, the frozen model bundle, error analysis, the final test |
| └─ [`data/`](src/solarsentinel/data) | The dataset pipeline: GOES flare lists, SHARP keywords, observations and labels, image cutouts |
| [`configs/`](configs) | `data.yaml`: every data rule. `experiments.yaml`: experiment, model, final-test, monitoring and deployment settings, including the sha256 pins for every downloaded file |
| [`deploy/`](deploy) | Dockerfiles and pinned image requirements, Prometheus config and alert rules (`prometheus/`), Grafana dashboard and provisioning (`grafana/`), helper tools |
| [`tests/`](tests) | Unit, API and deployed-system tests (`pytest`) |
| [`samples/`](samples) | Three small magnetogram files to try the system with |
| [`experiments/results/`](experiments/results) | One JSON per training or evaluation run, with predictions as Parquet; final-test, monitoring and test evidence in `m5/` |
| [`documentation/`](documentation) | Reports, the final-test pre-registration, figures |
| [`videos/`](videos) | Where the demo video lives |
| `*.ipynb` | `playground.ipynb` (data exploration), `training_experiments.ipynb` (first model exploration), `milestone4_experiments.ipynb` (Milestone 4 experiments), all executed with outputs |
| `pyproject.toml`, `uv.lock`, `requirements.txt`, `.python-version` | Pinned environment (Python 3.13) |
| [`CLAUDE.md`](CLAUDE.md) | The standing rules I gave Claude Code (see section 8) |

**How this maps to the course template:** the template's `deployment/` is `deploy/` plus `compose.yaml`;
`monitoring/prometheus` and `monitoring/grafana` are `deploy/prometheus` and `deploy/grafana`, kept next to the
Dockerfiles because `compose.yaml` mounts them from there; `src/models/` holds model *code*, and the trained model is
downloaded (section 9); `src/data/` sample data is `samples/`; `src/requirements.txt` is `requirements.txt` at the
root, next to `pyproject.toml`.

## 3. System entry point: running the system

There is no single `main.py`: the system is five cooperating services, and `compose.yaml` is what starts them.

### 3.1 With Docker (recommended)

Needs only [Docker](https://docs.docker.com/get-docker/) with Compose v2. No GPU, no credentials, no local data, no
environment variables: the model bundle and the data come from the public bucket over HTTPS, and every file is
checked against a sha256 pinned in `configs/experiments.yaml`.

```bash
git clone https://github.com/adamajane/artificial-intelligence-systems-egn6216.git
cd artificial-intelligence-systems-egn6216
docker compose up --build -d
docker compose ps          # wait until scorer shows "healthy"; the first build takes about 5 minutes
```

Then open (all ports are bound to 127.0.0.1 only):

| What | URL |
| --- | --- |
| Dashboard (Streamlit) | http://127.0.0.1:8501 |
| Monitoring (Grafana, read-only) | http://127.0.0.1:3000 |
| Alerts (Prometheus) | http://127.0.0.1:9090/alerts |
| Scorer API health | http://127.0.0.1:8000/healthz |

By default the `replay` container replays 2015 (the validation year) through the scorer as fast as it can, about 600
regions in under a minute, and the dashboard shows that run. Stop with `docker compose down`; add `-v` to also delete
the store and the downloaded data.

To replay the 2016–17 test period instead (about 170 MB more to download):

```bash
FETCH_SETS=replay REPLAY_SPLIT=replay docker compose up -d replay
```

The Tracking page stays empty for that replay: the 2016–17 outcome file is not published, and the final-test
evaluation itself is in `experiments/results/m5/`.

### 3.2 Try it

- **Dashboard:** *Overview* ranks the regions at the replay clock; *Region detail* shows the magnetogram the model
  saw; *Tracking* shows how the forecasts did, using only outcomes already known at that time; *About* is the model
  card.
- **Score a file:** on the dashboard's *Score a file* page, drop one of the files in [`samples/`](samples). The
  dashboard sends it to the scorer and shows ALERT or no alert, the region's rank and the latency. Nothing is stored.
  `samples/3_invalid_truncated.Br.fits` is a broken file, so you can watch it get rejected.
- **The API directly:**

  ```bash
  curl -s -F fits=@samples/1_good_AR12673_2017-09-05_1200.Br.fits \
       -F 'meta={"harpnum": 7115, "t_rec": "2017.09.05_12:00:00_TAI", "quality": 0, "source": "test"}' \
       http://127.0.0.1:8000/v1/score/fits
  ```

  The answer is JSON with `"alert": true`, the bundle ID, a request ID and the latency. The truncated file returns
  HTTP 422 with `"reason": "fits_unreadable"`.
- **The backend:** `docker compose logs -f scorer` prints one JSON line per request (request ID, status or reject
  reason, bundle ID, region, latency).

### 3.3 Without Docker (uv)

The same services run directly with [uv](https://docs.astral.sh/uv/) and Python 3.13 (pinned in `.python-version`).
Prometheus and Grafana are not included this way.

```bash
uv sync                                                     # creates .venv from uv.lock
uv run python -m solarsentinel.serve.fetch bundle dev       # model + 2015 data into data/ (about 74 MB, sha256-checked)

# terminal 1: the scorer
uv run uvicorn solarsentinel.serve.api:app --host 127.0.0.1 --port 8000

# terminal 2: replay 2015 through it into data/store/solarsentinel.db, then start the dashboard
uv run python -m solarsentinel.serve.driver --split val --run-id local_val --kind demo \
  --reason "local run" --scorer-url http://127.0.0.1:8000 \
  --outcomes processed/v2/m5/outcomes_val.parquet --drop-uncut
uv run streamlit run src/solarsentinel/serve/dashboard.py
```

`requirements.txt` is exported from `uv.lock` (`uv export --format requirements-txt --no-hashes -o requirements.txt`)
for tools that need pip.

### 3.4 Settings

All optional. Set them in the shell or in an untracked `.env` next to `compose.yaml`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `FETCH_SETS`, `REPLAY_SPLIT` | `dev`, `val` | Which data to download and replay (`replay`, `replay` for 2016–17) |
| `SLOT_SECONDS` | `0` | Wall-clock seconds per 6-hour slot; `2` gives a replay you can watch |
| `REPLAY_EXTRA` | `--drop-uncut` | Extra driver flags, including fault switches: `--stall-after`, `--scale-br 2.0 --scale-from ...`, `--skip-slots`, `--corrupt-every N` |
| `SOLARSENTINEL_MODE` | scorer: `probability`; dashboard: the mode the final test chose (`ranking`) | `probability` or `ranking`; setting it applies to both |
| `GRAFANA_ADMIN_PASSWORD` | unset | Without it Grafana has no login at all (anonymous read-only) |
| `JSOC_EMAIL` | unset | Only for rebuilding the dataset from JSOC (section "Data"); never needed to run the system |

### 3.5 Tests

```bash
uv run python -m solarsentinel.serve.fetch bundle dev       # if not done yet: the tests use the bundle and 2015 data
uv run pytest
```

On a fresh clone this gives 41 passed and 15 skipped. Thirteen of the skipped tests check the deployed system and
need a running stack; one compares against a raw training image that only the full data mirror has; one needs the
stretched cutouts from the Milestone 4 experiment (`processed/v2/experiments/m4/` in the bucket). To run the system
tests against the Docker stack:

```bash
mkdir -p data/store
docker compose cp replay:/app/data/store/solarsentinel.db data/store/stack.db
SOLARSENTINEL_SYSTEM_TEST=1 SYSTEM_STORE=data/store/stack.db SYSTEM_RUN=<run id from the dashboard> \
  uv run pytest tests/test_system.py
```

### 3.6 Notebooks

The notebooks read anonymously from the public bucket, so they need no credentials and no local data. Open one in
VS Code with the project's `.venv` kernel, run it headless with
`uv run jupyter nbconvert --to notebook --execute --inplace playground.ipynb`, or use the Colab badge at the top.

## 4. Video demonstration

**▶ [Watch the demo video on YouTube](https://www.youtube.com/watch?v=CjmM2Otnamo)** (unlisted, 5 min 12 s). It shows:

1. Starting the system's containers from a terminal with Docker Compose.
2. The operator dashboard (Streamlit).
3. Breaking it: a broken file uploaded on the dashboard's *Score a file* page is rejected by the scorer, and the
   Grafana monitoring dashboard counts the rejected input and its reason.
4. Prometheus showing every scrape target as up.

The video does not show the backend logs or the scorer API. To see them yourself, follow section 3.2: the `curl` call
to the scorer, the truncated sample file that gets rejected, and `docker compose logs -f scorer`. The
deliberate-failure runs and the alerts they raised are logged in
[`experiments/results/m5/tests/`](experiments/results/m5/tests) (section 6).

## 5. Deployment strategy

**Docker Compose on one machine.** The system is five containers on a private network:

| Service | Image | Job |
| --- | --- | --- |
| `scorer` | `deploy/scorer.Dockerfile` (Python 3.13 slim, CPU-only PyTorch) | The frozen model behind FastAPI: input checks, cutout, score, threshold. Exposes `/v1/score`, `/v1/score/fits`, `/healthz`, `/metrics` |
| `replay` | `deploy/dashboard.Dockerfile` | Downloads the data (sha256-checked), replays it slot by slot through the scorer into the SQLite store, reveals outcomes 24 h of replay time later, computes monitoring signals S1–S5 |
| `dashboard` | same image | Streamlit dashboard; reads the store, and sends *Score a file* uploads to the scorer |
| `prometheus` | `prom/prometheus:v3.5.0` | Scrapes the scorer and the replay monitor every 5 s; evaluates the alert rules |
| `grafana` | `grafana/grafana:12.0.0` | The monitoring dashboard, provisioned from `deploy/grafana/` |

Design choices:

- **Model delivery.** The trained model (45 MB) is downloaded from the public bucket while the scorer image is built
  and must match the bundle ID (a sha256) pinned in `configs/experiments.yaml`, so the image is self-contained and a
  wrong file stops the build.
- **Hardening.** Every container runs with a read-only root filesystem (only `/tmp` and the named data volumes are
  writable), all Linux capabilities dropped and `no-new-privileges`; the Python services run as a non-root user; every host port is bound to
  127.0.0.1. The images hold no credentials and no `.env`
  ([`experiments/results/m5/tests/gitleaks.txt`](experiments/results/m5/tests/gitleaks.txt)).
- **Pinned versions.** Base images, Prometheus and Grafana are pinned by version, and
  `deploy/requirements-*.txt` pin every package to the versions in `uv.lock`.
- **Measured.** From a clean clone (images and build cache removed) to the first dashboard page with data took
  343 s on an Apple M2 Pro ([`experiments/results/m5/tests/pr4_clean_clone.txt`](experiments/results/m5/tests/pr4_clean_clone.txt)).
  On the 2016–17 test the system scored 5,101 regions in 84 s. The p95 request round trip to the scorer was 18.9 ms
  per region, and 21 ms per region end to end, including the replay driver
  ([`latency_throughput_final_test.json`](experiments/results/m5/tests/latency_throughput_final_test.json)).

## 6. Monitoring and metrics

**Prometheus** collects the metrics and evaluates the alert rules
([`deploy/prometheus/rules.yml`](deploy/prometheus/rules.yml)); **Grafana** shows them on one dashboard. Both start
with `docker compose up` and need no setup. Firing alerts are listed at http://127.0.0.1:9090/alerts.

**What is collected.** The scorer exports request counts by endpoint and status (`scorer_requests_total`), rejects
by reason (`scorer_rejects_total`), latency (`scorer_request_seconds`) and the loaded model (`scorer_bundle_info`).
The replay driver exports the replay clock and the five signals below, computed in replay time.

**The five signals, what each tells me, and when I act** (thresholds in `configs/experiments.yaml`, `m5.monitoring`):

| Signal | What it would tell me | Fires when | What I do |
| --- | --- | --- | --- |
| **S1 Data age** | The input feed has stopped, so the newest forecast is getting old | Newest data older than 12 h | The dashboard shows a STALE banner with the last known values; check the feed |
| **S2 Input checks** | The input has changed: broken files, or a unit or calibration change in the magnetograms | Over 10% of a batch rejected, or the 30-day median field strength outside 0.67–1.5× the training data | Hold alerts with an "input check" notice and compare with HMI calibration notes |
| **S3 Alert share** | The model is alerting much more or less often than in validation | 30-day alert share above 2× or below 0.5× the 2015 share (17.6%) | Review together with S4 |
| **S4 Calibration** | The probabilities no longer match how often flares actually happen | 30-day mean probability ÷ observed flare rate outside 0.5–2 | Report it in replay; recalibrate in live use; switch to ranking mode (as happened on the test) |
| **S5 Scorer health** | The scorer is failing or slow | 5xx errors over 1% of requests, p95 latency over 100 ms, or the scorer unreachable for 15 s | Check `docker compose logs scorer` and restart; the dashboard shows NO DATA, never "no flare" |

**What happened on the real 2016–17 replay** (2,804 six-hour steps;
[`latency_throughput_final_test.json`](experiments/results/m5/tests/latency_throughput_final_test.json)):

- **S4** fired on 322 steps: the over-forecasting the pre-registration predicted, because flares were rarer than in
  training.
- **S3** fired on 1,219 steps (43%). As tuned, it would cry wolf at solar minimum; its band needs retuning.
- **S1** fired on 35 steps where the data itself has gaps (up to 120 h without a usable image).
- **S5** fired on 3 steps, all at warm-up: in the first three slots of the run, with only 4–12 requests in the
  window, the p95 latency was 115–167 ms against the 100 ms limit. Its error check never fired.
- **S2** stayed quiet.

The deliberate-failure runs (a withheld batch, doubled field values, a stopped scorer) and the alerts each one
raised are logged in [`experiments/results/m5/tests/`](experiments/results/m5/tests)
(`deliberate_failure_log.txt`, `monitoring_demo_alerts.log`).

## 7. Project documentation

Everything is in [`documentation/`](documentation):

- **Project proposal**, original and revised (AI System project proposal template): [`documentation/proposal/`](documentation/proposal)
- **Milestone documents** (Milestones 2–4, and 5–6): [`documentation/milestones/`](documentation/milestones)
- **Final project report** (IEEE conference format): [`SolarSentinel_Final_Report.pdf`](documentation/SolarSentinel_Final_Report.pdf)
- **One-page summary** from the final presentation: [`SolarSentinel_one-pager.pdf`](documentation/SolarSentinel_one-pager.pdf)
- **Final-test pre-registration:** [`final-test-preregistration.md`](documentation/final-test-preregistration.md)
- **Figures:** experiment results, architecture diagram, dashboard screenshots

## 8. Version control practices

- **History.** Over 40 commits from 5 October to 9 December 2026, one or more per project step, each with a message
  saying what changed; the final cleanup was done on a branch and merged through pull requests.
- **Branching.** `main` is the working line. Larger steps ran in separate git worktrees on their own branches and
  were merged once finished (for example `worktree-step4-cutouts` and `worktree-step5-playground`). Short steps were
  committed straight to `main`.
- **Reviewing my own changes.** Each work session ended with a written work report (what changed, why, the numbers
  and where they came from). I read it and checked the key numbers against the expected values in the plan before
  committing. Data rules live only in `configs/data.yaml`, and the processed dataset is versioned (`v1`, `v2`)
  instead of being changed in place.
- **Integrity of the final test.** The test rules were committed and pushed before any test image was scored
  (commit `6c6e68e`). The evaluation code refuses to read test labels unless that file is committed and unchanged,
  and it logs every read in
  [`experiments/results/m5/replay_label_access.jsonl`](experiments/results/m5/replay_label_access.jsonl).
- **No secrets in git.** `.env` is gitignored, bucket writes use Google Application Default Credentials (no key
  files), and gitleaks found no leaks in the full history or in the images.

**Help I received.** I designed the project and made the decisions, with feedback from the course instructor,
Professor Andrea Ramirez-Salgado, on the proposal and milestones. A classmate, Muneeb Muhammad, peer-reviewed the
system after the in-class demo on 1 December 2026; the final report discusses the three points the review raised.
I used **Claude** (claude.ai) to discuss the design, to write the step-by-step plans and to draft the milestone
documents, and **Claude Code** to write most of the implementation from those plans,
under the rules in [`CLAUDE.md`](CLAUDE.md) (plan first, ask before any data export, commit or upload). The plans
are kept in the history ([`documentation/README.md`](documentation/README.md)).

## 9. Not applicable, and why

| Template item | Why it is not here |
| --- | --- |
| `src/main.py` | The system is five services, so `compose.yaml` is the entry point (section 3) |
| Trained model files in the repository | The model is 45 MB and lives in the public bucket, pinned by sha256; the scorer image downloads it at build time, and `uv run python -m solarsentinel.serve.fetch bundle` downloads it for local use. Direct link: [`models/solarsentinel-resnet18-pad-0101774eb973.pt`](https://storage.googleapis.com/solarsentinel_ai-systems-egn6216/models/solarsentinel-resnet18-pad-0101774eb973.pt) |
| The full dataset | About 6 GB, in the public bucket (section "Data"); `samples/` holds three files for testing |
| Kubernetes, multi-host orchestration | One machine and one user, so Compose is enough; the course brief advises against infrastructure added only to look sophisticated |
| Cloud hosting (Cloud Run) | Planned as optional and not built: the time went into the final test and monitoring. The images are ready for it (they read `$PORT` and hold no credentials) |
| CI/CD pipeline | Not set up. Tests run locally; the deployed-system tests need a running stack and the downloaded data |
| Live data ingestion | The minimum system the proposal committed to is a replay of historical data; a live feed from JSOC is the next step |
| Experiment tracker (Weights & Biases) | Mentioned in the proposal, not used: each run writes a JSON with its settings, data hashes and metrics to `experiments/results/` |

---

## Data: sources, licenses and how the dataset is built

**How it is built.** Every rule is in [`configs/data.yaml`](configs/data.yaml), and each step is a module in
`src/solarsentinel/data/` (`uv run python -m solarsentinel.data.<step> --help`; JSOC downloads need `JSOC_EMAIL` in
`.env`). In short:

- **Snapshots:** one per active region every 6 hours (00, 06, 12, 18 UTC; the nearest SHARP record within 60 minutes,
  preferring records without a quality flag), for regions with a NOAA number within 60° of the central meridian.
- **Label:** 1 if a flare of class M1.0 or above (GOES-15 science-quality scale) attributed to that region peaks in
  the next 24 hours. Flares are matched to regions through the NOAA event lists, with a location fallback when the
  list has no region number.
- **Splits by time:** train 2011–2014, validation 2015, test 2016–17, with 27-day gaps (about one solar rotation)
  between them, so that snapshots of the same region close in time never sit on both sides of a split (dataset
  `v2`).
- **Images:** the SHARP radial-field (`Br`) cutout, padded to square and resized to 128 × 128.
- **Size (`processed/v2/observations.parquet`):** 35,337 snapshots: 25,051 train (823 regions, 4.3% followed by a
  flare), 5,185 validation (172 regions, 4.0%), 5,101 test (183 regions, 1.5%). The model was trained on a stratified
  sample of 3,117 training images, because downloading every image from JSOC was projected at about 25 hours.

**Sources and licenses:**

| Source | Version | URL | Retrieved (UTC) | License / credit |
| --- | --- | --- | --- | --- |
| GOES-15 XRS science-quality flare summary (NOAA NCEI): flare class, used as label | `v2-3-0`, yearly netCDF files 2011–2017 | [ncei.noaa.gov/…/xrsf-l2-flsum_science](https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/science/xrs/goes15/xrsf-l2-flsum_science/) | 2026-10-06 | "These data may be redistributed and used without restriction." (file metadata) |
| GOES XRS operational flare event reports (NOAA NGDC): NOAA region numbers | yearly text reports 2011–2016; 2015 = `_modifiedreplacedmissingrows`; 2017 = `-ytd` (ends 2017-06-28) | [ngdc.noaa.gov/…/x-rays/goes/xrs](https://www.ngdc.noaa.gov/stp/space-weather/solar-data/solar-features/solar-flares/x-rays/goes/xrs/) | 2026-10-06 | US Government work, public domain |
| SWPC daily solar event reports (NOAA SWPC): region numbers for 2017-06-29 → 12-31 | daily `YYYYMMDDevents.txt` | [ngdc.noaa.gov/…/solar_event_reports](https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports/solar_event_reports/) | 2026-10-06 | US Government work, public domain |
| SDO/HMI SHARP keywords (JSOC): 18 summary parameters per 12-min record | series `hmi.sharp_cea_720s`, keyword queries with `drms` 0.9.1 | [jsoc.stanford.edu](http://jsoc.stanford.edu/) | 2026-10-06 | NASA open data, free to redistribute. Credit: "Courtesy of NASA/SDO and the HMI science team." |
| SDO/HMI SHARP `Br` cutouts (JSOC): radial-field images (pilot week, training sample, 2016–17 test) | series `hmi.sharp_cea_720s`, segment `Br`; JSOC export requests in the retrieval logs | [jsoc.stanford.edu](http://jsoc.stanford.edu/) | 2026-10-06 to 2026-11-21 | NASA open data, free to redistribute. Credit: "Courtesy of NASA/SDO and the HMI science team." |

**Pretrained models,** loaded with `timm` 1.0.30 from the Hugging Face Hub:

| Model | Hugging Face repo | License | Used for |
| --- | --- | --- | --- |
| ResNet-18 | [`timm/resnet18.a1_in1k`](https://huggingface.co/timm/resnet18.a1_in1k) | Apache-2.0 | The deployed model (fine-tuned) |
| DeiT-Tiny/16 | [`timm/deit_tiny_patch16_224.fb_in1k`](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k) | Apache-2.0 | Compared in the experiments, not selected |

Every downloaded file has an entry in a retrieval log stored next to it in the bucket, with the exact URL or JSOC
query, the retrieval time (UTC), the byte count and a sha256: `raw/goes/retrieval_log.json`,
`raw/jsoc/retrieval_log.json` and `raw/jsoc/sharp_cea_720s_Br/pilot/retrieval_log.json`.

### Bucket layout

`gs://solarsentinel_ai-systems-egn6216` is public-read. Objects are also reachable over HTTPS as
`https://storage.googleapis.com/solarsentinel_ai-systems-egn6216/<path>`. Use path-style URLs only, because the bucket
name contains `_`.

```
gs://solarsentinel_ai-systems-egn6216/
├── raw/                          # byte-for-byte copies of source files; never edited
│   ├── goes/                     # flare summaries, operational and SWPC event reports, retrieval_log.json
│   └── jsoc/                     # SHARP keywords (monthly Parquet) and Br FITS files, retrieval logs
├── interim/                      # flares.parquet, flares_attributed.parquet (flare ↔ region matching)
├── processed/
│   ├── v1/                       # first curated dataset (kept unchanged)
│   └── v2/                       # the dataset used by the model and the system
│       ├── observations.parquet  # one row per (region, 6-h slot): keywords, label, split, flags
│       ├── split_audit.json, manifest.json
│       ├── cutouts/              # training and validation images: YYYY-MM.npy (float16 [N, 128, 128]) + index.parquet
│       ├── replay/               # 2016–17 test images, target list, input checks
│       ├── m5/                   # coverage per slot, 2015 outcomes for the Tracking page
│       └── experiments/m4/       # stretched cutouts for the Milestone 4 pad-vs-stretch experiment
└── models/                       # the frozen model bundle (.pt) and its card (.json)
```

## License

Code in this repository: MIT, see [`LICENSE`](LICENSE). Data and pretrained models: see the tables above.
