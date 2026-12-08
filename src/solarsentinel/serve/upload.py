"""On-demand scoring for the dashboard's "Score a file" page (live demo): one raw SHARP Br FITS file -> the scorer.

The page reads the record's identity (HARPNUM, T_REC, QUALITY, NOAA_ARS) from the file's own FITS header, sends the
file unchanged to the scorer's ``POST /v1/score/fits`` (which cuts it out with the same ``cutout_rules`` functions
that built the training data) and shows the answer. Nothing is written to the prediction store, so stored runs (the
final test) stay exactly as they were. The request still goes through the scorer's input checks, logs and
``/metrics``, so it shows up in Prometheus and Grafana like any other.

Standard library + requests only: the dashboard image has no astropy and no torch. The header reader handles plain
FITS headers (2880-byte blocks of 80-character cards); it never decodes image data (that is the scorer's job).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

import requests

BLOCK, CARD = 2880, 80
T_REC_IN = re.compile(r"^(\d{4})\.(\d{2})\.(\d{2})_(\d{2}):(\d{2}):(\d{2})(?:\.\d+)?_TAI$")
SOURCE = "walkthrough"  # a source the scorer accepts (api.ScoreMeta); marks these requests as demo traffic in its logs

REJECT_TEXT = {
    "not_fits": "This is not a FITS file, so there is no magnetogram to score.",
    "no_harpnum": "The file header has no region number (HARPNUM), so it is not a SHARP record.",
    "no_t_rec": "The file header has no readable record time (T_REC).",
    "no_quality": "The file header has no HMI quality flag (QUALITY).",
    "fits_unreadable": "The scorer could not read the image in this file: it may be truncated or damaged.",
    "body_over_limit": "The file is larger than the scorer accepts.",
    "bad_metadata": "The record details in the file header did not pass the scorer's checks.",
    "out_of_range": "The magnetic field values are outside the physical range the scorer accepts "
                    "(a unit or calibration error upstream?).",
    "non_finite_values": "The image contains infinite values.",
    "all_nan": "The image has no valid pixels.",
    "bad_shape": "The image does not have the size the model expects.",
    "bad_dtype": "The image has the wrong number format.",
    "malformed_form": "The request to the scorer was malformed.",
    "unsupported_media_type": "The request to the scorer was malformed.",
    "scorer_unreachable": "The scoring service is not answering.",
    "internal_error": "The scoring service failed on this file.",
}


def explain(reason: str | None) -> str:
    """Plain-language text for a reject reason code (scorer or local)."""
    return REJECT_TEXT.get(str(reason or "").split(":")[0], "The scorer refused the file.")


# ---------------------------------------------------------------- FITS header


def _value(s: str):
    """Value part of a FITS card (columns 11-80): quoted string, logical, integer, float, or the raw text."""
    s = s.strip()
    if s.startswith("'"):
        out, i = [], 1
        while i < len(s):
            if s[i] == "'":
                if i + 1 < len(s) and s[i + 1] == "'":  # '' is an escaped quote
                    out.append("'")
                    i += 2
                    continue
                break
            out.append(s[i])
            i += 1
        return "".join(out).rstrip()
    v = s.split("/", 1)[0].strip()
    if v in ("T", "F"):
        return v == "T"
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


def fits_header(raw: bytes, max_hdus: int = 3) -> dict:
    """Keywords from the headers of the first ``max_hdus`` HDUs (first occurrence wins). {} if not a FITS file.

    SHARP Br files are Rice-compressed: an empty primary HDU, then a binary-table extension whose header carries
    the SHARP keywords (HARPNUM, T_REC, QUALITY, NOAA_AR, NOAA_ARS, ...).
    """
    if not raw.startswith(b"SIMPLE  ="):
        return {}
    out: dict = {}
    pos = 0
    for _ in range(max_hdus):
        hdr: dict = {}
        ended = False
        while pos + CARD <= len(raw):
            card = raw[pos:pos + CARD].decode("ascii", "replace")
            pos += CARD
            key = card[:8].strip()
            if key == "END":
                ended = True
                break
            if key and card[8:10] == "= ":
                hdr[key] = _value(card[10:])
        for k, v in hdr.items():
            out.setdefault(k, v)
        if not ended:
            break
        pos = -(-pos // BLOCK) * BLOCK  # the header is padded to whole blocks
        naxis = int(hdr.get("NAXIS") or 0)
        n = 0
        if naxis:
            n = 1
            for i in range(1, naxis + 1):
                n *= int(hdr.get(f"NAXIS{i}") or 0)
        size = abs(int(hdr.get("BITPIX") or 8)) // 8 * int(hdr.get("GCOUNT") or 1) * (int(hdr.get("PCOUNT") or 0) + n)
        pos += -(-size // BLOCK) * BLOCK  # skip this HDU's data
        if pos >= len(raw):
            break
    return out


def t_rec_api(t_rec) -> str | None:
    """'2017.09.05_12:00:00.000_TAI' (FITS header) -> '2017.09.05_12:00:00_TAI' (API, store). None if unreadable."""
    m = T_REC_IN.match(str(t_rec or "").strip())
    return None if m is None else "{}.{}.{}_{}:{}:{}_TAI".format(*m.groups())


def record_meta(hdr: dict) -> tuple[dict | None, dict, str | None]:
    """(meta for /v1/score/fits or None, display info, local reject reason or None)."""
    if not hdr:
        return None, {}, "not_fits"
    harp = hdr.get("HARPNUM")
    info = {"harpnum": harp, "noaa_ar": hdr.get("NOAA_AR"), "t_rec_header": hdr.get("T_REC")}
    if not isinstance(harp, int) or isinstance(harp, bool):
        return None, info, "no_harpnum"
    t_rec = t_rec_api(hdr.get("T_REC"))
    if t_rec is None:
        return None, info, "no_t_rec"
    q = hdr.get("QUALITY")
    if isinstance(q, str):
        try:
            q = int(q, 0)
        except ValueError:
            q = None
    if not isinstance(q, int) or isinstance(q, bool):
        return None, info, "no_quality"
    ars = re.sub(r"[^0-9,]", "", str(hdr.get("NOAA_ARS") or "")).strip(",") or None
    meta = {"harpnum": harp, "t_rec": t_rec, "quality": q, "source": SOURCE, **({"noaa_ars": ars} if ars else {})}
    info |= {"t_rec": t_rec, "quality": q, "noaa_ars": ars}
    return meta, info, None


# ---------------------------------------------------------------- scorer call


@dataclass
class Result:
    ok: bool
    status: int | None  # HTTP status, None if the scorer did not answer
    reason: str | None  # reject / error reason code, None if scored
    round_trip_ms: float
    body: dict = field(default_factory=dict)


def score_fits(url: str, raw: bytes, filename: str, meta: dict, timeout: float = 30.0) -> Result:
    """POST one FITS file to the scorer. Never raises for network or HTTP errors: the page shows them as states."""
    t0 = time.perf_counter()
    try:
        r = requests.post(f"{url.rstrip('/')}/v1/score/fits",
                          files={"fits": (filename or "upload.fits", raw, "application/octet-stream")},
                          data={"meta": json.dumps(meta)}, timeout=timeout)
    except requests.RequestException as e:
        return Result(False, None, f"scorer_unreachable:{type(e).__name__}", (time.perf_counter() - t0) * 1e3)
    ms = (time.perf_counter() - t0) * 1e3
    try:
        body = r.json()
    except ValueError:
        body = {}
    if not isinstance(body, dict):
        body = {}
    if r.ok and "p" in body:
        return Result(True, r.status_code, None, ms, body)
    return Result(False, r.status_code, body.get("reason") or f"http_{r.status_code}", ms, body)
