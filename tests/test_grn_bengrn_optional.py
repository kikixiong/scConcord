"""Optional-dependency test for upstream BenGRN 1.2.4 legacy AUPRC/EPR scoring."""

from __future__ import annotations

import os

import numpy as np
import pytest
from scipy import sparse

from scconcord.eval.grn_han import compute_coexpression_baselines, score_han_features


def test_require_bengrn_flag_behavior() -> None:
    rng = np.random.default_rng(7)
    features = rng.uniform(0.0, 1.0, size=(4, 20, 8)).astype(np.float32)
    truth = np.zeros((4, 20), dtype=bool)
    truth[0, 5:10] = True
    truth[1, 10:15] = True
    truth[2, 15:19] = True
    truth[3, 1:4] = True

    must_have_bengrn = os.environ.get("SCCONCORD_REQUIRE_BENGRN", "0") == "1"
    try:
        from bengrn.base import compute_pr as _  # noqa: F401
        has_bengrn = hasattr(np, "trapz")
    except ImportError:
        has_bengrn = False

    if must_have_bengrn:
        assert has_bengrn, "SCCONCORD_REQUIRE_BENGRN=1 set, but bengrn==1.2.4 with numpy<2.4 is unavailable"

    if has_bengrn:
        res = score_han_features(features, truth, require_bengrn=True)
        assert res["zero_shot_full"]["scorer"] == "bengrn_1_2_4"
        assert res["zero_shot_full"]["epr"] is not None or res["zero_shot_full"]["auprc_raw"] >= 0.0
        X = sparse.csr_matrix(rng.uniform(0.0, 3.0, size=(16, 20)).astype(np.float32))
        coexpr = compute_coexpression_baselines(X, np.array([0, 1, 2, 3]), truth, require_bengrn=True)
        assert coexpr["pearson_abs"]["full"]["scorer"] == "bengrn_1_2_4"
    else:
        with pytest.raises(RuntimeError, match="bengrn==1.2.4"):
            score_han_features(features, truth, require_bengrn=True)
