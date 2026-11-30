import numpy as np
import pandas as pd

from src.robustness import flags, shares


def test_shares_handles_waste_and_detailed_actions():
    assert shares((["take", "swing"], ["zone", "chase", "waste"]), np.array([0.4, 0.6]), np.array([0.5, 0.3, 0.2])) \
        == (0.6, 0.5)
    sw, oz = shares((["take", "controlled", "max"], ["FB_zone", "BR_zone", "OS_zone", "chase"]),
                    np.array([0.5, 0.2, 0.3]), np.array([0.3, 0.1, 0.1, 0.5]))
    assert np.isclose(sw, 0.5) and np.isclose(oz, 0.5)


def test_flags():
    row = lambda v, eq_sw, obs_sw, eq_oz, obs_oz: {"variant": v, "count": "0-0", "eq_swing": eq_sw, "obs_swing": obs_sw,
                                                   "eq_out_of_zone": eq_oz, "obs_out_of_zone": obs_oz}
    bc = pd.DataFrame([row("main", 0.45, 0.30, 0.60, 0.45),
                       row("same", 0.46, 0.30, 0.61, 0.45),     # no flag
                       row("moves", 0.60, 0.30, 0.60, 0.45),    # swing moves +0.15
                       row("flips", 0.45, 0.30, 0.40, 0.45),    # out-of-zone moves and now sits below observed
                       row("pure", 0.45, 0.30, 0.0, 0.45)])     # becomes pure (also moves and flips)
    f = flags(bc)
    assert set(f["variant"]) == {"moves", "flips", "pure"}
    assert "direction flips" in f[f["variant"] == "flips"]["reasons"].iloc[0]
    assert "pure strategy" in f[f["variant"] == "pure"]["reasons"].iloc[0]
