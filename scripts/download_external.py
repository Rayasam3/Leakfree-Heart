"""Download external ECG test cohorts from the PhysioNet/CinC Challenge 2021 (12-lead, 500 Hz, WFDB .hea + .mat).

    python scripts/download_external.py                                  # Chapman-Shaoxing (about 10,000 ECGs, ~1.3 GB)
    python scripts/download_external.py --subset chapman_shaoxing georgia  # two cohorts: China and USA
    python scripts/download_external.py --limit 300                      # first 300 ECGs per cohort (quick test)

These cohorts were never used for training, model selection or calibration. They are only read by:
    python -m leakfree_heart run-ecg --only external

PhysioNet/CinC Challenge 2021, version 1.0.3, licence CC BY 4.0.
Reyna M.A. et al., "Will two do? Varying dimensions in electrocardiography: the PhysioNet/Computing in Cardiology
Challenge 2021", Computing in Cardiology 48 (2021).  https://physionet.org/content/challenge-2021/1.0.3/
Chapman-Shaoxing: Zheng J. et al., Scientific Data 7:48 (2020).

The download is resumable: files that already exist are skipped, so you can simply run it again after an interruption.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = "https://physionet.org/files/challenge-2021/1.0.3/"
SUBSETS = ["chapman_shaoxing", "georgia", "ningbo", "cpsc_2018"]
UA = {"User-Agent": "leakfree-heart-external/1.0"}


def fetch(url: str, dest: Path, tries: int = 4, timeout: int = 60) -> bool:
    """Download one file; skip if present. Returns True on success."""
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for i in range(tries):
        try:
            r = requests.get(url, timeout=timeout, headers=UA)
            if r.status_code == 200 and r.content:
                tmp.write_bytes(r.content)
                tmp.replace(dest)
                return True
            if r.status_code in (403, 404):
                return False
        except requests.RequestException:
            pass
        time.sleep(1.0 + i)
    return False


def get_text(url: str) -> str | None:
    for i in range(3):
        try:
            r = requests.get(url, timeout=60, headers=UA)
            if r.status_code == 200:
                return r.text
            if r.status_code in (403, 404):
                return None
        except requests.RequestException:
            pass
        time.sleep(1.0 + i)
    return None


def list_records(base: str, subset: str) -> list[str]:
    """Record paths like 'training/chapman_shaoxing/g1/JS00001' (without extension)."""
    txt = get_text(base + "RECORDS")                                   # 1) the dataset-wide record list
    if txt:
        recs = [ln.strip().rstrip("/") for ln in txt.splitlines() if ln.strip().startswith(f"training/{subset}/")]
        full = [r for r in recs if r.count("/") >= 3]                   # training/<subset>/gN/<record>
        if full:
            return full
        out = []                                                       # the list names group folders only
        for g in recs:
            sub = get_text(base + g + "/RECORDS")
            out += [g + "/" + ln.strip() for ln in (sub or "").splitlines() if ln.strip()]
        if out:
            return out
    out, misses, g = [], 0, 1                                          # 2) per-group RECORDS files g1, g2, ...
    while misses < 2 and g < 200:
        d = f"training/{subset}/g{g}/"
        sub = get_text(base + d + "RECORDS")
        if sub:
            out += [d + ln.strip() for ln in sub.splitlines() if ln.strip()]
            misses = 0
        else:
            page = get_text(base + d)                                  # 3) the folder's file listing
            names = sorted(set(re.findall(r'href="([^"/]+)\.hea"', page or "")))
            if names:
                out += [d + n for n in names]
                misses = 0
            else:
                misses += 1
        g += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", nargs="+", default=["chapman_shaoxing"], choices=SUBSETS)
    ap.add_argument("--dest", default=str(ROOT / "data" / "raw" / "challenge2021"))
    ap.add_argument("--base-url", default=DEFAULT_BASE)
    ap.add_argument("--limit", type=int, default=0, help="download only the first N ECGs of each cohort (0 = all)")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    base = args.base_url if args.base_url.endswith("/") else args.base_url + "/"
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    print(f"[external] destination: {dest}")
    bad = 0
    for subset in args.subset:
        print(f"[external] {subset}: listing records ...")
        recs = list_records(base, subset)
        if not recs:
            print(f"\nCould not list the records of '{subset}' at {base}")
            print("Manual route: open https://physionet.org/content/challenge-2021/1.0.3/ , download the folder")
            print(f"training/{subset} and copy it so that this path exists:", dest / "training" / subset)
            bad += 1
            continue
        if args.limit:
            recs = recs[: args.limit]
        todo = [(base + r + ext, dest / (r + ext)) for r in recs for ext in (".hea", ".mat")]
        todo = [(u, d) for u, d in todo if not (d.exists() and d.stat().st_size > 0)]
        print(f"[external] {subset}: {len(recs)} ECGs, {len(todo)} files still to download")
        failed, done, t0 = [], 0, time.time()
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(fetch, u, d): u for u, d in todo}
            for fut in as_completed(futs):
                done += 1
                if not fut.result():
                    failed.append(futs[fut])
                if done % 2000 == 0 or done == len(todo):
                    print(f"   {done}/{len(todo)} files  ({time.time() - t0:.0f}s, {len(failed)} failed)", flush=True)
        if failed:
            print(f"{len(failed)} files failed (first: {failed[0]}). Run the script again to retry them.")
            bad += len(failed) > 0.005 * max(1, len(todo))
    if bad:
        return 1
    print("\n[external] done. Next:  python -m leakfree_heart run-ecg --only external")
    return 0


if __name__ == "__main__":
    sys.exit(main())
