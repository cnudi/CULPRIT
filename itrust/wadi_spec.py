"""WADI (A2, 19 Nov 2019 release): units, a system graph from the public documentation and tag conventions, attacks.

Documentation used (this file was frozen before any method was run on the attack data):
  [W]   Ahmed, Palleti and Mathur, "WADI: a water distribution testbed for research in the design of secure cyber
        physical systems" (CySWater 2017), as summarized in Adepu et al., arXiv:1906.02279: P1 primary grid (raw water
        tanks fed through 1_MV_001; raw water pump 1_P_003 lifts water to the elevated reservoir (ER); drain valves),
        P2 secondary grid (ER tanks; booster pumps; consumer tanks filled by modulating valves along a demand pattern,
        drained through solenoid valves when full; water-quality stations P2A and P2B), P3 return grid.
  [ISA] instrument tags XXX_YYY_ZZZ: FIC/PIC are flow/pressure controllers with set point SP, measurement PV and
        output CO; MCV a modulating valve; MV a motorized valve; SV a solenoid valve; LS a level switch; FQ a flow
        totalizer; LT, FIT, PIT, AIT level, flow, pressure and analyser transmitters.
  [T]   table_WADI.pdf of the A2 release, which names the points attacks act on and where two of them "should be
        reflected" (2_MCV_007 -> 2_PIT_002, 2_FIT_002; booster set point -> 2_FIT_003, 2_PIT_003).
Edges are lagged (parent at t-1 -> child at t).  Generic process knowledge as for SWaT: a tank level integrates its
inflows minus outflows; valves and pumps that fill or empty a tank act on its level; a controller's output follows
its set point and measurement, its valve or pump follows the output, and the measurement follows the valve or pump.
Four columns are empty in both files (2_LS_001_AL, 2_LS_002_AL, 2_P_001_STATUS, 2_P_002_STATUS) and are dropped.
"""

DROP = ["2_LS_001_AL", "2_LS_002_AL", "2_P_001_STATUS", "2_P_002_STATUS"]
CONS = ["101", "201", "301", "401", "501", "601"]


def unit_of(c):
    if c.startswith("1_") or c == "PLANT_START_STOP_LOG":
        return "P1"
    if c.startswith("2A_"):
        return "P2A"
    if c.startswith("2B_"):
        return "P2B"
    if c.startswith("3_"):
        return "P3"
    if c == "TOTAL_CONS_REQUIRED_FLOW" or any(c.startswith(p) for p in ("2_FIC_", "2_FQ_", "2_SV_")) or \
            any(c.startswith("2_%s_%s" % (k, x)) for k in ("LS", "MCV", "MV") for x in CONS):
        return "P2-consumers"
    if c.startswith("2_") or c == "LEAK_DIFF_PRESSURE":
        return "P2-supply"
    raise KeyError(c)


UNITS = ["P1", "P2-supply", "P2-consumers", "P2A", "P2B", "P3"]

E = []
# P1: raw water tanks [W]
E += [("1_MV_001_STATUS", "1_FIT_001_PV"), ("1_FIT_001_PV", "1_LT_001_PV")]
E += [("1_P_00%d_STATUS" % k, "1_LT_001_PV") for k in range(1, 7)]                 # pumps on the raw water tanks
E += [("1_MV_00%d_STATUS" % k, "1_LT_001_PV") for k in (2, 3, 4)]                    # drain and other valves
E += [("1_LT_001_PV", "1_MV_001_STATUS"), ("1_LT_001_PV", "1_LS_001_AL"), ("1_LT_001_PV", "1_LS_002_AL")]
E += [("1_LT_001_PV", "1_P_00%d_STATUS" % k) for k in range(1, 7)]                 # pump protection
E += [("2_LT_00%d_PV" % e, "1_P_00%d_STATUS" % k) for e in (1, 2) for k in range(1, 7)]   # ER asks for water [W]
# P2 supply: ER tanks, booster, distribution line
E += [("1_P_00%d_STATUS" % k, "2_FIT_001_PV") for k in range(1, 7)]
E += [("2_MV_003_STATUS", "2_FIT_001_PV"), ("2_MV_006_STATUS", "2_FIT_001_PV")]      # ER inlet valves [W]
E += [("2_FIT_00%d_PV" % f, "2_LT_00%d_PV" % e) for f in (1, 2, 3) for e in (1, 2)]   # ER levels: in - out
E += [("2_LT_00%d_PV" % e, v) for e in (1, 2) for v in ("2_MV_003_STATUS", "2_MV_006_STATUS")]
E += [("2_LT_00%d_PV" % e, "2_PIT_001_PV") for e in (1, 2)]                          # head of the reservoir
E += [("2_PIC_003_SP", "2_PIC_003_CO"), ("2_PIC_003_PV", "2_PIC_003_CO"),             # booster pressure loop [ISA]
      ("2_PIC_003_CO", "2_P_003_SPEED"), ("2_PIC_003_CO", "2_P_004_SPEED"),
      ("2_PIT_003_PV", "2_PIC_003_PV")]
E += [(p, m) for p in ("2_P_003_SPEED", "2_P_004_SPEED", "2_P_003_STATUS", "2_P_004_STATUS")
      for m in ("2_PIT_003_PV", "2_FIT_003_PV")]                                     # [T] booster -> 2_FIT/PIT_003
E += [("TOTAL_CONS_REQUIRED_FLOW", "2_P_00%d_STATUS" % k) for k in (3, 4)]           # booster runs on demand [W]
E += [("2_LT_002_PV", "2_P_00%d_STATUS" % k) for k in (3, 4)]
E += [("2_MCV_007_CO", "2_PIT_002_PV"), ("2_MCV_007_CO", "2_FIT_002_PV"),             # [T] leak valve
      ("2_FIT_002_PV", "2_PIT_002_PV"),
      ("2_PIT_001_PV", "LEAK_DIFF_PRESSURE"), ("2_PIT_002_PV", "LEAK_DIFF_PRESSURE")]
# P2 consumers: one flow loop and one tank per consumer [W, ISA]
for x in CONS:
    fic = "2_FIC_%s_" % x
    E += [("TOTAL_CONS_REQUIRED_FLOW", fic + "SP"), (fic + "SP", fic + "CO"), (fic + "PV", fic + "CO"),
          (fic + "CO", "2_MCV_%s_CO" % x),
          ("2_MCV_%s_CO" % x, fic + "PV"), ("2_MV_%s_STATUS" % x, fic + "PV"), ("2_PIT_003_PV", fic + "PV"),
          ("2_PIT_002_PV", fic + "PV"), (fic + "PV", "2_FQ_%s_PV" % x),
          (fic + "PV", "2_LS_%s_AH" % x), (fic + "PV", "2_LS_%s_AL" % x),
          ("2_SV_%s_STATUS" % x, "2_LS_%s_AH" % x), ("2_SV_%s_STATUS" % x, "2_LS_%s_AL" % x),
          ("2_LS_%s_AH" % x, "2_SV_%s_STATUS" % x), ("2_LS_%s_AH" % x, "2_MV_%s_STATUS" % x),
          ("2_LS_%s_AL" % x, "2_MV_%s_STATUS" % x), ("TOTAL_CONS_REQUIRED_FLOW", "2_MV_%s_STATUS" % x),
          ("2_MCV_%s_CO" % x, "2_FIT_003_PV"), ("2_SV_%s_STATUS" % x, "3_LT_001_PV")]   # booster feeds consumers;
                                                                                         # drains go to the return grid
# P3 return grid [W]
E += [("3_P_00%d_STATUS" % k, m) for k in range(1, 5) for m in ("3_LT_001_PV", "3_FIT_001_PV")]
E += [("3_MV_00%d_STATUS" % k, "3_FIT_001_PV") for k in (1, 2, 3)]
E += [("3_LT_001_PV", "3_LS_001_AL")] + [("3_LT_001_PV", "3_P_00%d_STATUS" % k) for k in range(1, 5)]
E += [("3_FIT_001_PV", "1_LT_001_PV")]                                                  # water returns to P1
EDGES = sorted(set(E))

# ----------------------------------------------------------------------------- attacks (table_WADI.pdf, A2)
# (id, start, attacked points).  Times are local; the A2 attack file starts at 2017-10-09 18:00:00 and its labels
# run 3 s behind the table.  Attack 13's label sits at 00:07:33 on 11 Oct, twelve hours before the table time, and the
# data show the booster set point changing at 12:07 (2_PIC_003_SP 1 -> 0.5 -> 0.25 -> 1), so the table time is used.
# "P1 dosing" (attack 14: "stop chemical dosing to the raw water") names no point; it is a P1 attack.
ATTACKS = [
    (1, "2017-10-09 19:25:00", ["1_MV_001_STATUS"]),
    (2, "2017-10-10 10:24:10", ["1_FIT_001_PV"]),
    (3, "2017-10-10 10:55:00", ["2_LT_002_PV", "1_AIT_001_PV"]),
    (5, "2017-10-10 11:30:40", ["2_MCV_%s_CO" % x for x in CONS]),
    (6, "2017-10-10 13:39:30", ["2_MCV_101_CO", "2_MCV_201_CO"]),
    (7, "2017-10-10 14:48:17", ["1_AIT_002_PV", "2_MV_003_STATUS"]),
    (8, "2017-10-10 17:40:00", ["2_MCV_007_CO"]),
    (9, "2017-10-11 10:55:00", ["1_P_006_STATUS"]),
    (10, "2017-10-11 11:17:54", ["1_MV_001_STATUS", "1_P_003_STATUS"]),
    (11, "2017-10-11 11:36:31", ["2_MCV_007_CO"]),
    (12, "2017-10-11 11:59:00", ["2_MCV_007_CO"]),
    (13, "2017-10-11 12:07:30", ["2_PIC_003_SP"]),
    (14, "2017-10-11 12:16:00", ["P1 dosing"]),
    (15, "2017-10-11 15:26:30", ["2_LT_002_PV", "1_AIT_001_PV"]),
]
TABLE_END = {13: "2017-10-11 12:10:52"}


def attack_targets(entry):
    pts = set(entry[2])
    return {("P1" if p == "P1 dosing" else unit_of(p)) for p in pts}, pts
