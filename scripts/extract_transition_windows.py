"""
extract_transition_windows.py

Purpose
-------
You already have (a) whole-night sleep staging done for 14 ANPHY-format subjects,
and (b) this boundary spreadsheet marking, for each subject, the [Pre-10 epoch, Post-10 epoch]
window around sleep onset and around awakening.

This script does NOT re-detect anything. It just takes boundaries you've already
determined and crops the matching raw EDF for each subject down to two short
segments:
    1. sleep-onset transition window
    2. awakening transition window

so your downstream traveling-wave / spectral-trajectory analysis only ever
touches these windows instead of the full night.

How boundary times are interpreted
-----------------------------------
The spreadsheet columns are labelled "...epoch..." but the cell values are
written directly in seconds (e.g. "3840 s"), NOT epoch indices. This script
takes them at face value as seconds from the start of the recording (raw.crop
uses seconds relative to raw.first_samp / recording start), since that's what
the numbers in the sheet actually are. If your onset marker in your staging
scripts is epoch-indexed instead (epoch_number * epoch_length_sec), swap
`sheet_value_is_seconds = True` to False below and set EPOCH_LEN_SEC.

Two subjects have caveats you should look at manually before trusting the
auto-cut window (they're flagged, not silently dropped):
  - Subject 1:  "Only 4 epoch W with 6 epoch of L in awakening transition window"
  - Subject 3:  "Post 10 Epoch do not have W epoch but only 10 L epoch"
  - Subject 25: "Only post 2 epoch of L was there"
  - Subject 27: "only post 7 epoch of L was there"
  - Subject 26*: flagged "LIL ODD SIGNAL (F4)"
These are carried through as `flag` in the returned boundary table -- decide
per-subject whether to still auto-cut or handle manually.

Usage
-----
    python extract_transition_windows.py \
        --boundaries extraction_of_sleep_wake_transition_window__2_.xlsx \
        --raw-dir /path/to/anphy/edf/files \
        --out-dir  /path/to/output

Raw file naming: this assumes each subject's EDF lives in
`{raw_dir}/sub-{N}/*.edf` or `{raw_dir}/sub-{N}.edf` (ANPHY's own layout is
`sub-XX` folders per subject) -- edit `find_subject_edf()` below to match
your actual folder layout once you point --raw-dir at it.
"""

import argparse
import re
from pathlib import Path

import pandas as pd

try:
    import mne
except ImportError as e:
    raise SystemExit(
        "This script needs mne (`pip install mne --break-system-packages`) "
        "to read/crop/save EDF recordings."
    ) from e


# --------------------------------------------------------------------------
# 1. Parse the boundary spreadsheet into a clean table
# --------------------------------------------------------------------------

def parse_seconds(val):
    """'3840 s' / '26880s' / '30960  s' -> 3840.0 . NaN stays NaN."""
    if pd.isna(val):
        return None
    digits = re.sub(r"[^0-9.]", "", str(val))
    return float(digits) if digits else None


def parse_subject_no(val):
    """'26*' -> (26, True) ; 26 -> (26, False)."""
    s = str(val).strip()
    flagged = "*" in s
    n = int(re.sub(r"[^0-9]", "", s))
    return n, flagged


def load_boundaries(xlsx_path: str) -> pd.DataFrame:
    p = Path(xlsx_path)
    if not p.exists():
        # Check standard project locations
        proj_root = Path(__file__).resolve().parent.parent
        alt_paths = [
            proj_root / "data" / "ground_truth" / "extraction of sleep wake transition window.xlsx",
            proj_root / "extraction of sleep wake transition window.xlsx",
            proj_root / "data" / "ground_truth" / p.name,
        ]
        for alt in alt_paths:
            if alt.exists():
                p = alt
                break
    raw_df = pd.read_excel(p)
    raw_df = raw_df.dropna(subset=["Subject no"])
    # Keep only rows that actually look like "12" or "26*" -- drops the
    # trailing legend/footnote row (e.g. "* LIL ODD SIGNAL (F4)27") that
    # otherwise slips past a plain dropna.
    is_real_subject = raw_df["Subject no"].astype(str).str.match(r"^\s*\d+\*?\s*$")
    raw_df = raw_df[is_real_subject]

    rows = []
    for _, r in raw_df.iterrows():
        subject_no, subj_flagged = parse_subject_no(r["Subject no"])
        onset_pre = parse_seconds(r["Pre 10 wake( W) epoch"])
        onset_post = parse_seconds(r["Post 10 epoch of N2/N3"])
        wake_pre = parse_seconds(r["Pre 10 epoch of  last sleep stage N1/N2/N3/R"])
        wake_post = parse_seconds(r["Post 10 epoch of W( if not then consider L too)"])

        comment = r.get("Comments")
        comment1 = r.get("Comments.1")
        flag = subj_flagged or pd.notna(comment) or pd.notna(comment1)

        rows.append(
            {
                "subject_no": subject_no,
                "onset_tmin_sec": onset_pre,
                "onset_tmax_sec": onset_post,
                "onset_marker_sec": parse_seconds(
                    r["Sleep onset epoch( first stable N2 epoch) "]
                ),
                "wake_tmin_sec": wake_pre,
                "wake_tmax_sec": wake_post,
                "wake_marker_sec": parse_seconds(r["Awakening epoch (First stable W)"]),
                "group": r.get("Group "),
                "awakening_type": r.get("Unnamed: 12"),
                "flag": flag,
                "flag_reason": " | ".join(
                    str(x) for x in (comment, comment1) if pd.notna(x)
                )
                or ("odd signal marker on subject no" if subj_flagged else ""),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 2. Locate + load each subject's raw EDF
# --------------------------------------------------------------------------

def find_subject_edf(raw_dir: Path, subject_no: int) -> Path:
    """
    ANPHY-Sleep ships one folder per subject (e.g. EPCTL01/ or sub-01/) containing
    the combined PSG+HD-EEG EDF+D file.
    """
    raw_dirs_to_check = [raw_dir]
    proj_root = Path(__file__).resolve().parent.parent
    for alt_d in [proj_root / "ANPHY DATA", proj_root / "data" / "raw"]:
        if alt_d.exists() and alt_d not in raw_dirs_to_check:
            raw_dirs_to_check.append(alt_d)

    for d in raw_dirs_to_check:
        candidates = (
            list(d.glob(f"EPCTL{subject_no:02d}/*.edf"))
            + list(d.glob(f"*EPCTL{subject_no:02d}*/*.edf"))
            + list(d.glob(f"sub-{subject_no:02d}/*.edf"))
            + list(d.glob(f"sub-{subject_no}/*.edf"))
            + list(d.glob(f"sub{subject_no:02d}*.edf"))
            + list(d.glob(f"*{subject_no:02d}*/*.edf"))
            + list(d.glob(f"*{subject_no:02d}*.edf"))
        )
        if candidates:
            return candidates[0]
            
    raise FileNotFoundError(
        f"No EDF found for subject {subject_no} under {raw_dir} "
        "-- check the folder layout and update find_subject_edf()."
    )
    return candidates[0]


def load_raw(edf_path: Path):
    # preload=False keeps this cheap; crop() + load_data() below only pulls
    # the samples inside the two short windows we actually want.
    return mne.io.read_raw_edf(edf_path, preload=False, verbose="ERROR")


# --------------------------------------------------------------------------
# 3. Cut the two transition windows
# --------------------------------------------------------------------------

def crop_window(raw, tmin_sec: float, tmax_sec: float):
    """Return an independent copy of `raw` cropped to [tmin_sec, tmax_sec]."""
    if tmin_sec is None or tmax_sec is None:
        return None
    win = raw.copy().crop(tmin=tmin_sec, tmax=tmax_sec)
    win.load_data()
    return win


def extract_subject_windows(raw, boundary_row: pd.Series):
    onset_win = crop_window(
        raw, boundary_row["onset_tmin_sec"], boundary_row["onset_tmax_sec"]
    )
    wake_win = crop_window(
        raw, boundary_row["wake_tmin_sec"], boundary_row["wake_tmax_sec"]
    )
    return onset_win, wake_win


# --------------------------------------------------------------------------
# 4. Driver
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boundaries", required=True, help="Path to the boundary xlsx")
    ap.add_argument("--raw-dir", required=True, help="Folder containing subject EDF files")
    ap.add_argument("--out-dir", required=True, help="Where to write cropped windows")
    args = ap.parse_args()

    boundaries = load_boundaries(args.boundaries)
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for _, row in boundaries.iterrows():
        sid = row["subject_no"]
        if row["flag"]:
            print(f"[subject {sid}] FLAGGED -- {row['flag_reason']!r}. Check manually.")

        try:
            edf_path = find_subject_edf(raw_dir, sid)
        except FileNotFoundError as e:
            print(f"[subject {sid}] SKIPPED: {e}")
            continue

        raw = load_raw(edf_path)
        onset_win, wake_win = extract_subject_windows(raw, row)

        subj_out = out_dir / f"sub-{sid:02d}"
        subj_out.mkdir(exist_ok=True)

        # Save format is still open -- see the two commented options below.
        if onset_win is not None:
            # Option A: MNE .fif (keeps channel/montage metadata, easiest for
            # further MNE-based spectral/traveling-wave analysis)
            onset_win.info['description'] = 'wake_to_sleep'
            onset_win.save(subj_out / "onset_transition_raw.fif", overwrite=True)
            print(f"[subject {sid}] onset window: {row['onset_tmin_sec']}-"
                  f"{row['onset_tmax_sec']} s -> {subj_out/'onset_transition_raw.fif'}")
        if wake_win is not None:
            wake_win.info['description'] = 'sleep_to_wake'
            wake_win.save(subj_out / "awakening_transition_raw.fif", overwrite=True)
            print(f"[subject {sid}] awakening window: {row['wake_tmin_sec']}-"
                  f"{row['wake_tmax_sec']} s -> {subj_out/'awakening_transition_raw.fif'}")


if __name__ == "__main__":
    main()
