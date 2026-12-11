"""Tiny synthetic PTB-XL-shaped dataset for smoke tests (--demo). NEVER used for reported results."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def _beat(t, c, w, a):
    return a * np.exp(-((t - c) ** 2) / (2 * w ** 2))


def make_synthetic_ptbxl(root: Path, n_records: int = 400, seed: int = 0) -> Path:
    import wfdb

    rng = np.random.default_rng(seed)
    root = Path(root)
    n_pat = int(n_records * 0.85)
    rows = []
    t = np.arange(1000) / 100.0
    for i in range(n_records):
        pid = int(rng.integers(0, n_pat))
        abnormal = rng.random() < 0.55
        cls = str(rng.choice(["MI", "STTC", "CD", "HYP"])) if abnormal else "NORM"
        hr = rng.uniform(55, 100)
        age = int(rng.integers(20, 90))
        sig = np.zeros((1000, 12))
        for beat_t in np.arange(0.3, 10, 60 / hr):
            for li in range(12):
                st = 0.25 * (1 if cls in ("MI", "STTC") else 0) * (1 if li in (6, 7, 8) else 0.3)
                wide = 0.04 if cls == "CD" else 0.02
                amp = 1.0 + (0.6 if cls == "HYP" else 0) + 0.1 * rng.normal()
                sig[:, li] += _beat(t, beat_t, wide, amp) + _beat(t, beat_t + 0.25, 0.06, 0.2 + st) \
                    + _beat(t, beat_t - 0.15, 0.03, 0.1)
        sig += 0.03 * rng.normal(size=sig.shape)
        rel = f"records100/{i // 1000:05d}/{i:05d}_lr"
        out = root / Path(rel).parent
        out.mkdir(parents=True, exist_ok=True)
        wfdb.wrsamp(Path(rel).name, fs=100, units=["mV"] * 12, sig_name=LEADS, p_signal=sig,
                    fmt=["16"] * 12, write_dir=str(out))
        rows.append(dict(ecg_id=i + 1, patient_id=pid, age=age if age < 90 else 300, sex=int(rng.integers(0, 2)),
                         height=np.nan, weight=np.nan, scp_codes=str({cls: 100.0}),
                         strat_fold=int(rng.integers(1, 11)), filename_lr=rel, filename_hr=rel.replace("100", "500")))
    pd.DataFrame(rows).to_csv(root / "ptbxl_database.csv", index=False)
    scp = pd.DataFrame({"code": ["NORM", "MI", "STTC", "CD", "HYP"], "diagnostic": [1] * 5,
                        "diagnostic_class": ["NORM", "MI", "STTC", "CD", "HYP"]})
    scp.to_csv(root / "scp_statements.csv", index=False)
    return root


def make_synthetic_challenge(root: Path, subset: str = "chapman_shaoxing", n_records: int = 160, seed: int = 1,
                             fs: int = 500) -> Path:
    """Tiny SYNTHETIC cohort in the PhysioNet Challenge 2021 format (WFDB header + MATLAB v4 'val', 500 Hz,
    leads in a shuffled order to exercise the reordering). NEVER used for reported results."""
    from scipy.io import savemat

    rng = np.random.default_rng(seed)
    codes = {"NORM": "426783006", "MI": "164865005,426783006", "STTC": "164934002,426783006",
             "CD": "59118001,426783006", "HYP": "164873001,426783006", "AF": "164889003"}
    names = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    out = Path(root) / "training" / subset / "g1"
    out.mkdir(parents=True, exist_ok=True)
    t = np.arange(10 * fs) / fs
    for i in range(n_records):
        cls = str(rng.choice(list(codes), p=[.4, .12, .12, .12, .12, .12]))
        hr = rng.uniform(55, 100)
        sig = np.zeros((len(t), 12))
        for bt in np.arange(0.3, 10, 60 / hr):
            for li in range(12):
                st = 0.25 * (cls in ("MI", "STTC")) * (1 if li in (6, 7, 8) else 0.3)
                wide = 0.04 if cls == "CD" else 0.02
                amp = 1.0 + (0.6 if cls == "HYP" else 0) + 0.1 * rng.normal()
                sig[:, li] += _beat(t, bt, wide, amp) + _beat(t, bt + 0.25, 0.06, 0.2 + st) + _beat(t, bt - 0.15, 0.03, 0.1)
        sig += 0.03 * rng.normal(size=sig.shape)
        order = rng.permutation(12)
        val = np.round(sig[:, order].T * 1000).astype(np.int16)              # 1000 adu per mV
        rec = f"JS{i + 1:05d}"
        savemat(str(out / f"{rec}.mat"), {"val": val}, format="4")
        age = int(rng.integers(20, 95))
        lines = [f"{rec} 12 {fs} {len(t)}"]
        lines += [f"{rec}.mat 16+24 1000/mV 16 0 {val[j, 0]} 0 0 {names[order[j]]}" for j in range(12)]
        lines += [f"#Age: {age}", f"#Sex: {'Female' if rng.random() < 0.45 else 'Male'}", f"#Dx: {codes[cls]}",
                  "#Rx: Unknown", "#Hx: Unknown", "#Sx: Unknown"]
        (out / f"{rec}.hea").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return Path(root)
