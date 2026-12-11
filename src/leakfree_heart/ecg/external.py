"""External validation data: PhysioNet/CinC Challenge 2021 subsets (Chapman-Shaoxing, Georgia, Ningbo, CPSC 2018).

The PTB-XL-trained models are applied unchanged. This module only reads the records and gives each one the same
binary label as PTB-XL: 0 = normal ECG, 1 = at least one diagnostic abnormality from the PTB-XL superclasses
MI / STTC / CD / HYP. The diagnoses are SNOMED-CT codes in the header line  #Dx: code,code,...

Label rule (written to mirror the PTB-XL rule, in which rhythm statements do not change the label):
  abnormal (1)  : at least one code in ABNORMAL_CODES (each one is mapped to an MI/STTC/CD/HYP superclass)
  normal   (0)  : every code is a sinus-rhythm statement (SINUS_CODES) and sinus rhythm (426783006) is present
  excluded      : anything else, e.g. atrial fibrillation or axis deviation without a diagnostic abnormality,
                  because PTB-XL has no matching class for such records (they are counted, not used)

Signals: 12 leads read from the WFDB header + MATLAB v4 file, reordered to the PTB-XL lead order, converted to mV,
resampled to 100 Hz and cut to the first 10 s (1000 samples), exactly the input shape the PTB-XL models were trained on.
Records shorter than 10 s are excluded (counted).
"""
from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd

from .data import LEAD_NAMES

SUBSETS = {"chapman_shaoxing": "Chapman-Shaoxing (China)", "georgia": "Georgia (USA)",
           "ningbo": "Ningbo (China)", "cpsc_2018": "CPSC 2018 (China)"}

SINUS_RHYTHM = "426783006"
# Sinus rhythm statements: in PTB-XL these are rhythm statements and do not change the normal/abnormal label.
SINUS_CODES = {SINUS_RHYTHM: "sinus rhythm", "426177001": "sinus bradycardia", "427084000": "sinus tachycardia",
               "427393009": "sinus arrhythmia"}

# SNOMED-CT code -> (PTB-XL superclass, name). Superclass assignment follows the PTB-XL SCP statements.
ABNORMAL_CODES = {
    # MI: myocardial infarction
    "164865005": ("MI", "myocardial infarction"), "164867002": ("MI", "old myocardial infarction"),
    "22298006": ("MI", "myocardial infarction"), "57054005": ("MI", "acute myocardial infarction"),
    "413444003": ("MI", "acute myocardial ischemia"), "164917005": ("MI", "Q wave abnormal"),
    # STTC: ST/T change
    "164934002": ("STTC", "T wave abnormal"), "59931005": ("STTC", "T wave inversion"),
    "428750005": ("STTC", "nonspecific ST-T abnormality"), "429622005": ("STTC", "ST depression"),
    "164931005": ("STTC", "ST elevation"), "164930006": ("STTC", "ST interval abnormal"),
    "111975006": ("STTC", "prolonged QT interval"), "55930002": ("STTC", "ST changes"),
    "426434006": ("STTC", "anterior ischemia"), "425419005": ("STTC", "inferior ischemia"),
    "425623009": ("STTC", "lateral ischemia"), "164937009": ("STTC", "U wave abnormal"),
    # CD: conduction disturbance
    "270492004": ("CD", "1st degree AV block"), "164947007": ("CD", "prolonged PR interval"),
    "195042002": ("CD", "2nd degree AV block"), "54016002": ("CD", "Mobitz I AV block"),
    "28189009": ("CD", "Mobitz II AV block"), "27885002": ("CD", "complete heart block"),
    "233917008": ("CD", "AV block"), "164909002": ("CD", "left bundle branch block"),
    "733534002": ("CD", "complete left bundle branch block"), "59118001": ("CD", "right bundle branch block"),
    "713427006": ("CD", "complete right bundle branch block"), "713426002": ("CD", "incomplete right bundle branch block"),
    "251120003": ("CD", "incomplete left bundle branch block"), "6374002": ("CD", "bundle branch block"),
    "445118002": ("CD", "left anterior fascicular block"), "445211001": ("CD", "left posterior fascicular block"),
    "698252002": ("CD", "nonspecific intraventricular conduction disorder"), "74390002": ("CD", "WPW pattern"),
    "195060002": ("CD", "ventricular pre-excitation"), "10370003": ("CD", "pacing rhythm"),
    # HYP: hypertrophy / enlargement
    "164873001": ("HYP", "left ventricular hypertrophy"), "89792004": ("HYP", "right ventricular hypertrophy"),
    "446358003": ("HYP", "right atrial hypertrophy"), "67741000119109": ("HYP", "left atrial enlargement"),
    "446813000": ("HYP", "left atrial hypertrophy"), "253352002": ("HYP", "left atrial abnormality"),
}


def label_from_codes(codes: list[str]) -> tuple[int | None, set[str], str]:
    """-> (label or None if excluded, set of PTB-XL superclasses, reason)."""
    codes = [c.strip() for c in codes if c.strip()]
    sup = {ABNORMAL_CODES[c][0] for c in codes if c in ABNORMAL_CODES}
    if sup:
        return 1, sup, "abnormal"
    if codes and all(c in SINUS_CODES for c in codes) and SINUS_RHYTHM in codes:
        return 0, {"NORM"}, "normal"
    if not codes:
        return None, set(), "no diagnosis"
    return None, set(), "other finding only (no PTB-XL class)"


# ------------------------------------------------------------------ reading one record
def parse_header(path: Path) -> dict:
    """Read a Challenge-2021 WFDB header. Returns fs, n_samples, per-lead gain/baseline/name, age, sex, codes."""
    lines = [ln.strip() for ln in Path(path).read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    first = lines[0].split()
    n_sig, fs, n_samp = int(first[1]), float(first[2].split("/")[0]), int(first[3])
    gains, bases, names, sigfile = [], [], [], None
    for ln in lines[1: 1 + n_sig]:
        p = ln.split()
        sigfile = p[0]
        g = p[2].split("/")[0]                              # "1000/mV" or "1000(0)/mV"
        if "(" in g:
            g, b = g.split("(")
            bases.append(float(b.rstrip(")")))
        else:
            bases.append(float(p[4]) if len(p) > 4 else 0.0)
        gains.append(float(g) if float(g) != 0 else 200.0)
        names.append(p[-1])
    age, sex, codes = np.nan, np.nan, []
    for ln in lines[1 + n_sig:]:
        if not ln.startswith("#"):
            continue
        k, _, v = ln[1:].partition(":")
        k, v = k.strip().lower(), v.strip()
        if k == "age":
            try:
                age = float(v)
            except ValueError:
                age = np.nan
        elif k == "sex":
            s = v.lower()
            sex = 1.0 if s.startswith("f") else 0.0 if s.startswith("m") else np.nan
        elif k == "dx":
            codes = [c for c in v.split(",") if c.strip()]
    return {"fs": fs, "n_samples": n_samp, "gains": np.array(gains), "baselines": np.array(bases), "leads": names,
            "sigfile": sigfile, "age": age, "sex_f": sex, "codes": codes}


def read_signal(hea: Path, h: dict | None = None) -> tuple[np.ndarray, float]:
    """-> (signal (n_samples, 12) in mV in PTB-XL lead order, fs)."""
    from scipy.io import loadmat
    h = h or parse_header(hea)
    mat = Path(hea).with_name(h["sigfile"]) if h["sigfile"] else Path(hea).with_suffix(".mat")
    raw = np.asarray(loadmat(str(mat))["val"], dtype=np.float64)        # (leads, samples)
    if raw.shape[0] != len(h["leads"]) and raw.shape[1] == len(h["leads"]):
        raw = raw.T
    sig = (raw - h["baselines"][:, None]) / h["gains"][:, None]
    pos = {n.upper(): i for i, n in enumerate(h["leads"])}
    missing = [n for n in LEAD_NAMES if n.upper() not in pos]
    if missing:
        raise ValueError(f"missing leads {missing}")
    return sig[[pos[n.upper()] for n in LEAD_NAMES]].T, h["fs"]


def to_model_input(sig: np.ndarray, fs: float, target_fs: int = 100, seconds: float = 10.0) -> np.ndarray | None:
    """Resample to 100 Hz (polyphase, anti-aliased) and keep the first 10 s. None if the record is shorter."""
    from scipy.signal import resample_poly
    fs_i = int(round(fs))
    if fs_i != target_fs:
        g = gcd(target_fs, fs_i)
        sig = resample_poly(sig, target_fs // g, fs_i // g, axis=0)
    n = int(round(target_fs * seconds))
    if len(sig) < n:
        return None
    out = sig[:n]
    return out if np.isfinite(out).all() else None


# ------------------------------------------------------------------ whole subset
def find_headers(root: Path, subset: str) -> list[Path]:
    root = Path(root)
    for base in (root / "training" / subset, root / subset):
        if base.exists():
            return sorted(base.rglob("*.hea"))
    return []


def load_subset(root: Path, subset: str, cache_dir: Path, min_seconds: float = 10.0, say=print):
    """-> (meta DataFrame, X float16 (N,1000,12) for the included records, exclusion table). Cached as .npy/.pkl."""
    cache_dir = Path(cache_dir)
    cx, cm, ce = (cache_dir / f"external_{subset}_X.npy", cache_dir / f"external_{subset}_meta.pkl",
                  cache_dir / f"external_{subset}_excluded.csv")
    heads = find_headers(root, subset)
    if not heads:
        raise FileNotFoundError(f"no records for '{subset}' under {root}")
    if cx.exists() and cm.exists() and ce.exists():
        meta = pd.read_pickle(cm)
        if meta.attrs.get("n_headers") == len(heads):
            return meta, np.load(cx, mmap_mode="r"), pd.read_csv(ce)
    rows, sigs, reasons = [], [], {}
    for i, hp in enumerate(heads):
        if i % 2000 == 0:
            say(f"[external] {subset}: reading {i}/{len(heads)} records ...")
        try:
            h = parse_header(hp)
        except Exception:  # noqa: BLE001
            reasons["unreadable header"] = reasons.get("unreadable header", 0) + 1
            continue
        lab, sup, why = label_from_codes(h["codes"])
        if lab is None:
            reasons[why] = reasons.get(why, 0) + 1
            continue
        if h["n_samples"] / h["fs"] < min_seconds:
            reasons[f"shorter than {min_seconds:g} s"] = reasons.get(f"shorter than {min_seconds:g} s", 0) + 1
            continue
        try:
            sig, fs = read_signal(hp, h)
            x = to_model_input(sig, fs, 100, 10.0)
        except Exception:  # noqa: BLE001
            x = None
        if x is None:
            reasons["unreadable or invalid signal"] = reasons.get("unreadable or invalid signal", 0) + 1
            continue
        age = h["age"]
        rows.append({"record": hp.stem, "label": lab, "superclasses": sup, "codes": ",".join(h["codes"]),
                     "age_years": min(age, 90.0) if np.isfinite(age) else np.nan, "sex_f": h["sex_f"],
                     "fs_original": h["fs"], "seconds_original": h["n_samples"] / h["fs"]})
        sigs.append(x.astype(np.float16))
    meta = pd.DataFrame(rows)
    meta.attrs["n_headers"] = len(heads)
    X = np.stack(sigs) if sigs else np.zeros((0, 1000, 12), np.float16)
    exc = pd.DataFrame([{"reason": "included", "n": len(meta)}] +
                       [{"reason": k, "n": v} for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])])
    exc.insert(0, "subset", subset)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cx, X)
    meta.to_pickle(cm)
    exc.to_csv(ce, index=False)
    return meta, X, exc
