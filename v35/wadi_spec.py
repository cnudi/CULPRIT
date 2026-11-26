"""WADI spec for the v35 check: the frozen spec, optionally without the ten edges tagged [T] (attack table)."""
import importlib.util
import os

_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "itrust", "wadi_spec.py")
_s = importlib.util.spec_from_file_location("wadi_spec_frozen", _p)
_m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_m)
ATTACKS, DROP, TABLE_END, UNITS, attack_targets, unit_of = _m.ATTACKS, _m.DROP, _m.TABLE_END, _m.UNITS, _m.attack_targets, _m.unit_of
T_EDGES = {(p, m) for p in ("2_P_003_SPEED", "2_P_004_SPEED", "2_P_003_STATUS", "2_P_004_STATUS") for m in ("2_PIT_003_PV", "2_FIT_003_PV")}
T_EDGES |= {("2_MCV_007_CO", "2_PIT_002_PV"), ("2_MCV_007_CO", "2_FIT_002_PV")}
assert T_EDGES <= set(_m.EDGES) and len(T_EDGES) == 10
EDGES = [e for e in _m.EDGES if not (os.environ.get("CULPRIT_NO_T") == "1" and e in T_EDGES)]
