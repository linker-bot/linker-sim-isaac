"""The station with O30 hands on the GPU: it loads, home touches nothing, the hands close to
"close" through HandAction and open again, the arms move (``o30_check.py``)."""

import importlib.resources
import json
import pathlib
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU"),
    pytest.mark.skipif(
        not (importlib.resources.files("linker_lw_v0") / "assemblies" / "lw_v0_o30" / "lw_v0_o30.xml").is_file(),
        reason="the installed linker-lw-v0 has no lw_v0_o30",
    ),
]

HERE = pathlib.Path(__file__).parent


def test_o30_station_closes_opens_and_moves():
    """Measured (RTX 4090, 2 environments): no contacts at home, while closing, open or with
    the arms moving; both hands within 0.01 rad of "close" after 0.48 s (final error 1e-13 rad)
    and of "open" after 0.48 s; every hand drive at least 4.4 N·m below its force limit; the
    arms' J1..J4 within 1e-3 rad of a 0.1 rad goal after 0.45 s, the palms moved 9.5 cm."""
    out = subprocess.run(
        [sys.executable, str(HERE / "o30_check.py"), "2"], capture_output=True, text=True, check=True, timeout=1200
    ).stdout
    r = json.loads(next(line for line in out.splitlines() if line.startswith("RESULT "))[7:])
    print(r)
    assert r["finite"] and r["hand_action_dim"] == 20 and r["action_dim"] == 7 + 7 + 20 + 20
    assert r["home_vs_open_preset"] < 1e-6
    assert r["home"]["max_contacts"] == 0 and r["home"]["max_drift_rad"] < 1e-4
    for phase in ("close", "open"):
        assert r[phase]["reached_s"] is not None and r[phase]["reached_s"] < 3.0
        assert r[phase]["final_error"] < 1e-3
        assert r[phase]["max_contacts"] == 0
        assert r[phase]["max_torque_over_cap"] <= -1 + 1e-3  # the torque guard
    assert r["close"]["shaft_error"] < 1e-6
    assert r["arm"]["reached_s"] is not None and r["arm"]["reached_s"] < 2.0 and r["arm"]["final_error"] < 1e-3
    assert min(r["arm"]["palm_moved_m"].values()) > 0.05
