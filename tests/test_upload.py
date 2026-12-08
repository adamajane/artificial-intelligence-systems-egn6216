"""The dashboard's "Score a file" helpers (serve/upload.py): FITS header reading, record metadata, scorer errors.

No stack needed. The end-to-end path (real FITS -> scorer /v1/score/fits) is covered by test_system.py against the
running stack and by the demo runbook check.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from solarsentinel.config import repo_root
from solarsentinel.serve import upload


def card(key: str, value) -> bytes:
    v = f"'{value}'" if isinstance(value, str) else ("T" if value is True else "F" if value is False else str(value))
    return f"{key:<8}= {v:>20}".ljust(80).encode()


def block(cards: list[bytes]) -> bytes:
    raw = b"".join(cards) + b"END".ljust(80)
    return raw + b" " * (-len(raw) % 2880)


def sharp_like(**kw) -> bytes:
    """Primary HDU without data + a binary-table extension carrying SHARP keywords (like a Rice-compressed Br file)."""
    primary = block([card("SIMPLE", True), card("BITPIX", 8), card("NAXIS", 0), card("EXTEND", True)])
    keys = {"HARPNUM": 7115, "T_REC": "2017.09.05_12:00:00.000_TAI", "QUALITY": 0, "NOAA_AR": 12673, "NOAA_ARS": "12673   "} | kw
    ext = block([card("XTENSION", "BINTABLE"), card("BITPIX", 8), card("NAXIS", 2), card("NAXIS1", 8), card("NAXIS2", 2),
                 card("PCOUNT", 0), card("GCOUNT", 1)] + [card(k, v) for k, v in keys.items() if v is not None])
    data = b"\0" * 16
    return primary + ext + data + b"\0" * (-len(data) % 2880)


def test_header_and_meta_from_sharp_like_file():
    meta, info, why = upload.record_meta(upload.fits_header(sharp_like()))
    assert why is None
    assert meta == {"harpnum": 7115, "t_rec": "2017.09.05_12:00:00_TAI", "quality": 0, "source": "walkthrough", "noaa_ars": "12673"}
    assert info["noaa_ar"] == 12673


def test_several_noaa_regions():
    meta, _, _ = upload.record_meta(upload.fits_header(sharp_like(NOAA_ARS="12674,12679")))
    assert meta["noaa_ars"] == "12674,12679"


@pytest.mark.parametrize("raw, why", [(b"PNG not a fits file", "not_fits"), (b"", "not_fits"),
                                      (sharp_like(HARPNUM=None), "no_harpnum"), (sharp_like(T_REC="yesterday"), "no_t_rec"),
                                      (sharp_like(QUALITY=None), "no_quality")])
def test_local_rejects(raw, why):
    meta, _, reason = upload.record_meta(upload.fits_header(raw))
    assert meta is None and reason == why
    assert upload.explain(reason) != upload.explain("something_unknown")


def test_t_rec_formats():
    assert upload.t_rec_api("2017.09.05_12:00:00.000_TAI") == "2017.09.05_12:00:00_TAI"
    assert upload.t_rec_api("2017.09.05_12:00:00_TAI") == "2017.09.05_12:00:00_TAI"
    assert upload.t_rec_api("2017-09-05T12:00:00Z") is None


def test_quoted_string_escape():
    assert upload._value("'O''Brien'   / comment") == "O'Brien"
    assert upload._value("  42 / an int") == 42
    assert upload._value("T") is True


def test_scorer_unreachable_is_a_state_not_an_exception():
    r = upload.score_fits("http://127.0.0.1:9", b"SIMPLE  =", "x.fits", {"harpnum": 1}, timeout=2)
    assert not r.ok and r.status is None and r.reason.startswith("scorer_unreachable")


DEMO = repo_root() / "data/demo_inputs"


@pytest.mark.skipif(not DEMO.exists(), reason="local demo inputs only")
def test_real_demo_files():
    for f in sorted(Path(DEMO).glob("*.fits")):
        meta, _, why = upload.record_meta(upload.fits_header(f.read_bytes()))
        assert why is None and meta["harpnum"] in (7115, 6356), f.name
