"""SWaT (A1, Dec 2015): stage units, a system graph written from the documentation, and the attack table.

Documentation used (this file was frozen before any method was run on the attack data):
  [T2]  Goh et al., "A Dataset to Support Research in the Design of Secure Water Treatment Systems" (CRITIS 2016),
        Table 2 (what each sensor measures / each actuator does, and which sensor "controls" what) and Sec. 2.1
        (water path P1 raw water -> P2 chemical dosing -> P3 ultrafiltration (UF) -> P4 dechlorination (UV)
        -> P5 reverse osmosis (RO) -> P6 RO permeate storage and UF backwash).
  [GL]  "SWaT equipment list & glossary" (tanks T101, T301, T401, T601, T602; which instrument sits where).
Edges are lagged (parent at t-1 -> child at t), so feedback loops are allowed.  Generic process knowledge used:
a tank level integrates its metered inflow minus outflow; a transfer pump or inlet valve acts on the levels of
the tanks it connects; a dosing pump changes the quality reading it doses toward; a downstream analyser of the
same quantity reads the same water later.
"""

# ----------------------------------------------------------------------------- stages = units (one PLC each)
STAGES = {
    "P1": ["FIT101", "LIT101", "MV101", "P101", "P102"],
    "P2": ["AIT201", "AIT202", "AIT203", "FIT201", "MV201", "P201", "P202", "P203", "P204", "P205", "P206"],
    "P3": ["DPIT301", "FIT301", "LIT301", "MV301", "MV302", "MV303", "MV304", "P301", "P302"],
    "P4": ["AIT401", "AIT402", "FIT401", "LIT401", "P401", "P402", "P403", "P404", "UV401"],
    "P5": ["AIT501", "AIT502", "AIT503", "AIT504", "FIT501", "FIT502", "FIT503", "FIT504", "P501", "P502",
           "PIT501", "PIT502", "PIT503"],
    "P6": ["FIT601", "P601", "P602", "P603"],
}

# ----------------------------------------------------------------------------- documented edges (parent -> child)
EDGES = [
    # water path and level balances
    ("MV101", "FIT101"),                                     # [T2] MV-101 controls inflow; FIT-101 meters it
    ("FIT101", "LIT101"), ("P101", "LIT101"), ("P102", "LIT101"),    # T101 level: inflow - outflow
    ("P101", "FIT201"), ("P102", "FIT201"), ("MV201", "FIT201"),     # [GL] FIT201: raw water to UF feed tank
    ("FIT201", "LIT301"), ("FIT301", "LIT301"),              # T301 level: inflow - outflow
    ("P301", "FIT301"), ("P302", "FIT301"),                  # [T2] UF feed pumps; FIT-301 UF flow
    ("FIT301", "LIT401"), ("MV302", "LIT401"),               # [T2] MV-302: UF -> dechlorination (T401)
    ("P401", "FIT401"), ("P402", "FIT401"), ("FIT401", "LIT401"),    # [T2] RO feed pumps; T401 outflow
    ("FIT401", "FIT501"), ("P501", "FIT501"), ("P502", "FIT501"),    # [T2] RO membrane inlet flow
    ("P501", "PIT501"), ("P502", "PIT501"),                  # [GL] PIT501 after the high-pressure pump
    ("FIT501", "FIT502"), ("FIT501", "FIT503"), ("FIT501", "FIT504"),   # membrane splits the inlet flow
    ("PIT501", "FIT502"), ("PIT501", "FIT503"),
    ("FIT502", "PIT502"), ("FIT503", "PIT503"), ("PIT501", "PIT503"),   # permeate and reject pressures
    ("P602", "FIT601"), ("MV301", "FIT601"),                 # [T2] backwash pump and valve; FIT-601 flow
    ("FIT301", "DPIT301"), ("FIT601", "DPIT301"),            # UF differential pressure follows the flow
    # control relations
    ("LIT101", "MV101"),                                     # inlet valve keeps the T101 level
    ("LIT101", "P101"), ("LIT101", "P102"), ("LIT301", "P101"), ("LIT301", "P102"),   # T101 -> T301 transfer
    ("LIT301", "MV201"),                                     # [T2] MV-201 controls flow to the UF feed tank
    ("LIT301", "P301"), ("LIT301", "P302"), ("LIT401", "P301"), ("LIT401", "P302"),   # T301 -> T401 transfer
    ("LIT401", "P401"), ("LIT401", "P402"),                  # T401 -> RO feed
    ("FIT201", "P201"), ("FIT201", "P202"), ("FIT201", "P203"), ("FIT201", "P204"),   # [T2] FIT-201 controls
    ("FIT201", "P205"), ("FIT201", "P206"),                  #      the dosing pumps
    ("AIT201", "P201"), ("AIT201", "P202"), ("AIT202", "P203"), ("AIT202", "P204"),   # [T2], Sec. 2.1: dosing
    ("AIT203", "P205"), ("AIT203", "P206"),                  #      when quality leaves its limits
    ("P201", "AIT201"), ("P202", "AIT201"), ("P203", "AIT202"), ("P204", "AIT202"),   # dosing moves the reading
    ("P205", "AIT203"), ("P206", "AIT203"),
    ("DPIT301", "MV301"), ("DPIT301", "MV302"), ("DPIT301", "MV303"), ("DPIT301", "MV304"),  # [T2] DPIT-301
    ("DPIT301", "P602"),                                     #      controls the backwash process
    ("FIT401", "UV401"),                                     # [T2] FIT-401 controls the UV dechlorinator
    ("AIT402", "P403"), ("AIT402", "P404"), ("AIT402", "P203"), ("AIT402", "P205"),   # [T2] AIT-402 controls
    ("P403", "AIT402"), ("P404", "AIT402"),                  #      NaHSO3 (P403/404 [GL]) and NaOCl dosing
    # the same quantity read downstream on the same water
    ("AIT203", "AIT402"), ("AIT402", "AIT502"), ("UV401", "AIT502"), ("P403", "AIT502"),   # ORP
    ("AIT202", "AIT501"),                                    # pH
    ("AIT201", "AIT503"), ("AIT503", "AIT504"),              # conductivity: feed -> RO feed -> permeate
]

# ----------------------------------------------------------------------------- attack table (List_of_attacks_Final)
# (list id, start "MM-DD HH:MM:SS", attack points as in the list).  Rows "No Physical Impact Attack" (5, 9, 12, 15, 18)
# have no labeled segment.  Rows 10 and 11 (both FIT-401) form one labeled segment, as do rows 27 and 28 (P-302 then
# P-302 and LIT-401 from 01:17:08); a window opening at the segment onset sees the first row's attack.  Rows 37-41 are
# dated 2015-01-02 in the list; the data and labels put them on 2016-01-02.  The labeled segment 12-29 06:30-06:42 has no
# row in the list (row 21, MV-101 and LIT-101, runs 18:30-18:42 that day) and is left out of the evaluation, but its
# label still keeps calibration windows away from it.  "DIT-301" in row 23 is DPIT-301.
ATTACKS = [
    (1, "12-28 10:29:14", ["MV101"]), (2, "12-28 10:51:08", ["P102"]), (3, "12-28 11:22:00", ["LIT101"]),
    (4, "12-28 11:47:39", ["MV504"]), (6, "12-28 12:00:55", ["AIT202"]), (7, "12-28 12:08:25", ["LIT301"]),
    (8, "12-28 13:10:10", ["DPIT301"]), (10, "12-28 14:16:20", ["FIT401"]), (13, "12-29 11:11:25", ["MV304"]),
    (14, "12-29 11:35:40", ["MV303"]), (16, "12-29 11:57:25", ["LIT301"]), (17, "12-29 14:38:12", ["MV303"]),
    (19, "12-29 18:10:43", ["AIT504"]), (20, "12-29 18:15:43", ["AIT504"]), (21, "12-29 18:30:00", ["MV101", "LIT101"]),
    (22, "12-29 22:55:18", ["UV401", "AIT502", "P501"]), (23, "12-30 01:42:34", ["P602", "DPIT301", "MV302"]),
    (24, "12-30 09:51:08", ["P203", "P205"]), (25, "12-30 10:01:50", ["LIT401", "P401"]),
    (26, "12-30 17:04:56", ["P101", "LIT301"]), (27, "12-31 01:17:08", ["P302", "LIT401"]),
    (29, "12-31 15:32:00", ["P201", "P203", "P205"]), (30, "12-31 15:47:40", ["LIT101", "P101", "MV201"]),
    (31, "12-31 22:05:34", ["LIT401"]), (32, "01-01 10:36:00", ["LIT301"]), (33, "01-01 14:21:12", ["LIT101"]),
    (34, "01-01 17:12:40", ["P101"]), (35, "01-01 17:18:56", ["P101", "P102"]), (36, "01-01 22:16:01", ["LIT101"]),
    (37, "01-02 11:17:02", ["P501", "FIT502"]), (38, "01-02 11:31:38", ["AIT402", "AIT502"]),
    (39, "01-02 11:43:48", ["FIT401", "AIT502"]), (40, "01-02 11:51:42", ["FIT401"]), (41, "01-02 13:13:02", ["LIT301"]),
]
_EXTRA = {"MV504": "P5"}           # attacked equipment that the historian does not record


def stage_of(point):
    for s, ps in STAGES.items():
        if point in ps:
            return s
    return _EXTRA[point]


def attack_targets(entry):
    """-> (set of attacked stages, set of attacked points)."""
    pts = set(entry[2])
    return {stage_of(p) for p in pts}, pts
