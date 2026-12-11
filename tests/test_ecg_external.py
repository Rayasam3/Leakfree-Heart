"""External-validation data reader: Challenge-2021 format, label rule, lead order, resampling (synthetic data only)."""
import numpy as np
import pytest

from leakfree_heart.ecg import external as E
from leakfree_heart.ecg.synthetic import make_synthetic_challenge


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    root = make_synthetic_challenge(tmp_path_factory.mktemp("c21"), "chapman_shaoxing", 40, seed=3)
    return root


def test_label_rule():
    assert E.label_from_codes(["426783006"])[0] == 0
    assert E.label_from_codes(["426783006", "426177001"])[0] == 0            # sinus bradycardia stays normal
    assert E.label_from_codes(["426177001"])[0] is None                    # no sinus-rhythm statement
    lab, sup, _ = E.label_from_codes(["164865005", "59118001", "426783006"])
    assert lab == 1 and sup == {"MI", "CD"}
    assert E.label_from_codes(["164889003"])[0] is None                    # AF alone: no PTB-XL class
    assert E.label_from_codes(["164889003", "164934002"])[0] == 1          # AF + T-wave abnormality
    assert E.label_from_codes([])[0] is None


def test_reader_reorders_leads_and_scales(cohort):
    hea = sorted(E.find_headers(cohort, "chapman_shaoxing"))[0]
    h = E.parse_header(hea)
    assert h["fs"] == 500 and len(h["leads"]) == 12 and h["codes"]
    sig, fs = E.read_signal(hea, h)
    assert sig.shape == (5000, 12)
    from scipy.io import loadmat
    raw = loadmat(str(hea.with_suffix(".mat")))["val"]
    j = [x.upper() for x in h["leads"]].index("V1")
    np.testing.assert_allclose(sig[:, 6], raw[j] / 1000.0)                 # V1 is column 6 in PTB-XL order
    x = E.to_model_input(sig, fs)
    assert x.shape == (1000, 12)
    np.testing.assert_allclose(x[::10].mean(), sig[::50][:100].mean(), atol=0.05)
    assert E.to_model_input(sig[:4000], fs) is None                        # shorter than 10 s


def test_load_subset_and_cache(cohort, tmp_path):
    meta, X, exc = E.load_subset(cohort, "chapman_shaoxing", tmp_path)
    assert X.shape == (len(meta), 1000, 12) and X.dtype == np.float16
    assert set(meta["label"].unique()) <= {0, 1}
    assert int(exc.set_index("reason").loc["included", "n"]) == len(meta)
    assert exc["n"].sum() == 40
    meta2, X2, _ = E.load_subset(cohort, "chapman_shaoxing", tmp_path)     # cached
    assert len(meta2) == len(meta) and np.array_equal(np.asarray(X2), X)
