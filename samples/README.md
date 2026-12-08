# Sample inputs

Three SDO/HMI SHARP `Br` files (radial magnetic field, series `hmi.sharp_cea_720s`, Rice-compressed FITS as JSOC
exports them) for trying the system without downloading the dataset. Drop them on the dashboard's **Score a file**
page, or send them to the scorer directly (README, section 3). `tests/test_upload.py` reads all three.

| File | Region | What it shows |
| --- | --- | --- |
| `1_good_AR12673_2017-09-05_1200.Br.fits` | HARP 7115 = NOAA AR 12673, 2017-09-05 12:00 TAI | A correct alert: ranked 1st of 4 regions with an ALERT. An X2.2 flare followed about 21 h later, and the X9.3 (the largest flare of solar cycle 24) about 3 h after that window. |
| `2_interesting_AR12500_missed_2016-02-15_0000.Br.fits` | HARP 6356 = NOAA AR 12500, 2016-02-15 00:00 TAI | A miss: a small region, no alert, yet an M1.7 flare followed. This is the model's known weakness (small regions). |
| `3_invalid_truncated.Br.fits` | first third of file 1 | A broken input: the header reads, the image does not. The scorer rejects it with reason `fits_unreadable` and the Grafana "Rejected" counter goes up. |

Both real files are from the 2016–17 final-test period, so the answers can be checked against the stored final run
(`m5_final_test_0101774eb973`).

**Source and license:** NASA SDO/HMI data from JSOC (jsoc.stanford.edu), free to redistribute. Credit: "Courtesy of
NASA/SDO and the HMI science team." The full dataset is not in this repository; see README, "Data".
