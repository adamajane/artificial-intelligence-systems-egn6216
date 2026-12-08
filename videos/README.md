# Demo video

**Watch it here:** _link to be added (unlisted YouTube)_

The screencast is hosted outside the repository because GitHub rejects files over 100 MB. It is about five minutes,
narrated, and was recorded on the final commit of `main`.

## What it shows

| Time | Part | What you see |
| --- | --- | --- |
| _0:00_ | Start it up | `docker compose up --build -d` from a terminal; the five containers come up; `docker compose ps` shows the scorer `healthy` |
| _–_ | Use it | Dashboard overview at 2017-09-05 12:00 UTC: AR 12673 ranked first with an ALERT; region detail with the magnetogram the model sees |
| _–_ | One real input | "Score a file": `samples/1_good_AR12673_2017-09-05_1200.Br.fits` goes to the scorer and comes back as ALERT, rank 1 of 4, the same answer the final test stored |
| _–_ | The backend | `docker compose logs scorer`: one JSON log line per request (request ID, status or reject reason, bundle ID, region, latency); the API's `/healthz` |
| _–_ | The metrics | Grafana: "Scored / Rejected (last 15 min)" count the requests just made; Prometheus `/alerts` lists the S1–S5 rules |
| _–_ | Break it | `samples/3_invalid_truncated.Br.fits` is rejected with reason `fits_unreadable` (Grafana: Rejected +1); then `docker compose stop scorer`: the page shows NO DATA ("not a forecast of 'no flare'") and the `ScorerDown` alert fires |

_Times are filled in once the video is recorded._
