"""HAI 21.03: attack timetable with target points, and a system graph written from the technical documentation
(hai_dataset_technical_details.pdf, sections "Boiler process control", "Turbine process control", "Water treatment
control", "P4: Hardware-in-the-loop simulator", and the physical boiler graph graph/boiler/phy_boiler.json).

Edges are lagged (parent at t-1 -> child at t), so feedback loops are allowed. Column names follow the 21.03 CSV
files; the documentation's names map as P2_AutoSD -> P2_ASD, P2_SCO -> P2_CO_rpm, P2_ManualSD -> P2_MSD,
P3_LH01/LL01 -> P3_LH/LL, and the table's "P2_LCV01D" (P3-LC-CO2) -> P3_LCV01D.
"""

# ----------------------------------------------------------------------------- components (control loops)
COMPONENTS = {
    "P1-PC": ["P1_B2004", "P1_B2016", "P1_PCV01D", "P1_PCV01Z", "P1_PCV02D", "P1_PCV02Z", "P1_PIT01"],
    "P1-LC": ["P1_B3004", "P1_LCV01D", "P1_LCV01Z", "P1_LIT01"],
    "P1-FC": ["P1_B3005", "P1_FCV03D", "P1_FCV03Z", "P1_FT03", "P1_FT03Z"],
    "P1-TC": ["P1_B4002", "P1_B4005", "P1_B400B", "P1_B4022", "P1_FCV01D", "P1_FCV01Z", "P1_FCV02D", "P1_FCV02Z",
              "P1_FT02", "P1_FT02Z", "P1_TIT01"],
    "P1-other": ["P1_FT01", "P1_FT01Z", "P1_PIT02", "P1_TIT02", "P1_PP01AD", "P1_PP01AR", "P1_PP01BD", "P1_PP01BR",
                 "P1_PP02D", "P1_PP02R", "P1_STSP"],
    "P2-SC": ["P2_ASD", "P2_CO_rpm", "P2_SIT01", "P2_SIT02", "P2_HILout", "P2_MSD", "P2_AutoGO", "P2_ManualGO",
              "P2_OnOff"],
    "P2-TC": ["P2_RTR", "P2_VTR01", "P2_VTR02", "P2_VTR03", "P2_VTR04", "P2_VXT02", "P2_VXT03", "P2_VYT02",
              "P2_VYT03", "P2_VT01", "P2_Emerg", "P2_TripEx", "P2_24Vdc"],
    "P3-LC": ["P3_LH", "P3_LL", "P3_LCV01D", "P3_LCP01D", "P3_LIT01", "P3_FIT01", "P3_PIT01"],
    "P4-STM": ["P4_ST_PS", "P4_ST_LD", "P4_ST_GOV", "P4_ST_PO", "P4_ST_FD", "P4_ST_PT01", "P4_ST_TT01"],
    "P4-HTM": ["P4_HT_PS", "P4_HT_LD", "P4_HT_PO", "P4_HT_FD"],
    "P4-grid": ["P4_LD"],
}

# ----------------------------------------------------------------------------- documented edges (parent -> child)
EDGES = [
    # P1-PC: PID on PIT01 toward B2016 drives PCV01D and PCV02D; valves set the pressure and the inflow FT01
    ("P1_B2004", "P1_B2016"), ("P4_ST_GOV", "P1_B2016"),
    ("P1_B2016", "P1_PCV01D"), ("P1_PIT01", "P1_PCV01D"), ("P1_B2016", "P1_PCV02D"), ("P1_PIT01", "P1_PCV02D"),
    ("P1_PCV01D", "P1_PCV01Z"), ("P1_PCV02D", "P1_PCV02Z"),
    ("P1_PCV01Z", "P1_PIT01"), ("P1_PCV02Z", "P1_PIT01"), ("P1_PCV01Z", "P1_FT01"), ("P1_FT01", "P1_FT01Z"),
    # P1-LC: PID on LIT01 toward B3004 with feed-forward from FCV03D; level integrates inflow minus outflow
    ("P1_B3004", "P1_LCV01D"), ("P1_LIT01", "P1_LCV01D"), ("P1_FCV03D", "P1_LCV01D"),
    ("P1_LCV01D", "P1_LCV01Z"), ("P1_LCV01Z", "P1_LIT01"), ("P1_FT01", "P1_LIT01"), ("P1_FT03", "P1_LIT01"),
    # PCV01 and LCV01 sit in series on the line into the return tank (phy_boiler.json: PCV01 <-> LCV01)
    ("P1_LCV01Z", "P1_FT01"), ("P1_LCV01Z", "P1_PIT01"),
    # P1-FC: PID on FT03 toward B3005; outflow through FCV03 from the return tank
    ("P1_B3005", "P1_FCV03D"), ("P1_FT03", "P1_FCV03D"), ("P1_FCV03D", "P1_FCV03Z"), ("P1_FCV03Z", "P1_FT03"),
    ("P1_LIT01", "P1_FT03"), ("P1_FT03", "P1_FT03Z"),
    # P1-TC: cascade; outer PID on TIT01 toward B4022 gives B4005, inner flow loop on FT02 drives FCV01D/FCV02D
    ("P1_B4002", "P1_B4022"), ("P4_ST_GOV", "P1_B4022"),
    ("P1_B4022", "P1_B4005"), ("P1_TIT01", "P1_B4005"), ("P1_B4005", "P1_B400B"),
    ("P1_B400B", "P1_FCV01D"), ("P1_FT02", "P1_FCV01D"), ("P1_B400B", "P1_FCV02D"), ("P1_FT02", "P1_FCV02D"),
    ("P1_FCV01D", "P1_FCV01Z"), ("P1_FCV02D", "P1_FCV02Z"),
    ("P1_FCV01Z", "P1_FT02"), ("P1_FCV02Z", "P1_FT02"), ("P1_FT02", "P1_FT02Z"), ("P1_FCV01Z", "P1_PIT02"),
    ("P1_FT02", "P1_TIT01"), ("P1_TIT02", "P1_TIT01"), ("P1_FT01", "P1_TIT01"),
    # P2-SC: the HIL steam-turbine model sets the speed reference; PID output CO_rpm drives the motor speed
    ("P4_ST_PO", "P2_HILout"), ("P4_ST_FD", "P2_HILout"), ("P2_HILout", "P2_ASD"),
    ("P2_ASD", "P2_CO_rpm"), ("P2_HILout", "P2_CO_rpm"), ("P2_SIT01", "P2_CO_rpm"),
    ("P2_CO_rpm", "P2_SIT01"), ("P2_SIT01", "P2_SIT02"),
    # P2-TC: vibration and phase follow the speed; limits RTR, VTR01-04 are presets; trip fires on exceedance
    ("P2_SIT01", "P2_VXT02"), ("P2_SIT01", "P2_VXT03"), ("P2_SIT01", "P2_VYT02"), ("P2_SIT01", "P2_VYT03"),
    ("P2_SIT01", "P2_VT01"), ("P2_SIT01", "P2_Emerg"), ("P2_RTR", "P2_Emerg"),
    ("P2_VTR01", "P2_Emerg"), ("P2_VTR02", "P2_Emerg"), ("P2_VTR03", "P2_Emerg"), ("P2_VTR04", "P2_Emerg"),
    ("P2_VXT02", "P2_Emerg"), ("P2_VXT03", "P2_Emerg"), ("P2_VYT02", "P2_Emerg"), ("P2_VYT03", "P2_Emerg"),
    # a trip stops the turbine: the run state and the speed command follow the emergency stop
    ("P2_Emerg", "P2_OnOff"), ("P2_TripEx", "P2_OnOff"), ("P2_OnOff", "P2_CO_rpm"), ("P2_OnOff", "P2_SIT01"),
    # P3-LC: HTM discharge/pumping demands and level set-points drive LCV01D and LCP01D; the pump fills the tank
    ("P4_HT_PO", "P3_LCV01D"), ("P4_HT_PS", "P3_LCV01D"), ("P3_LH", "P3_LCV01D"), ("P3_LL", "P3_LCV01D"),
    ("P3_LIT01", "P3_LCV01D"),
    ("P4_HT_PO", "P3_LCP01D"), ("P4_HT_PS", "P3_LCP01D"), ("P3_LH", "P3_LCP01D"), ("P3_LL", "P3_LCP01D"),
    ("P3_LIT01", "P3_LCP01D"),
    ("P3_LCP01D", "P3_FIT01"), ("P3_LCP01D", "P3_PIT01"), ("P3_FIT01", "P3_LIT01"), ("P3_LCV01D", "P3_LIT01"),
    # P4-STM: steam conditions come from the boiler; governor follows the schedule and the frequency deviation
    ("P1_PIT01", "P4_ST_PT01"), ("P1_TIT01", "P4_ST_TT01"),
    ("P4_ST_PS", "P4_ST_GOV"), ("P4_ST_FD", "P4_ST_GOV"), ("P4_LD", "P4_ST_LD"),
    ("P4_ST_GOV", "P4_ST_PO"), ("P4_ST_PT01", "P4_ST_PO"), ("P4_ST_TT01", "P4_ST_PO"),
    ("P4_ST_PO", "P4_ST_FD"), ("P4_ST_LD", "P4_ST_FD"), ("P4_HT_PO", "P4_ST_FD"), ("P4_HT_LD", "P4_ST_FD"),
    # P4-HTM: hydro turbine output follows its schedule, the discharge of the water-treatment process and frequency
    ("P4_LD", "P4_HT_LD"), ("P4_HT_PS", "P4_HT_PO"), ("P4_HT_FD", "P4_HT_PO"), ("P3_FIT01", "P4_HT_PO"),
    ("P4_HT_PO", "P4_HT_FD"), ("P4_HT_LD", "P4_HT_FD"), ("P4_ST_PO", "P4_HT_FD"), ("P4_ST_LD", "P4_HT_FD"),
]
# Edges read off the documentation in a second pass (section "P1-TC": "cascade control with feedforward compensation
# to the flow controller based on the water flow"; section "P4: HIL": "the output power of the STM was controlled by
# an internal steam governor")
EDGES += [("P1_FT01Z", "P1_B400B"), ("P4_ST_PO", "P4_ST_GOV"), ("P4_ST_LD", "P4_ST_GOV")]

# Documented conversions (point table): a converted point is a static function of its source at the current and two
# previous seconds, with no dynamics of its own. "sqrt": differential-pressure flow meters (mmH2O -> l/h);
# "lin": digital values the HIL derives from the boiler's pressure and temperature.
CONVERSIONS = {"P1_FT01Z": ("P1_FT01", "sqrt"), "P1_FT02Z": ("P1_FT02", "sqrt"), "P1_FT03Z": ("P1_FT03", "sqrt"),
               "P4_ST_PT01": ("P1_PIT01", "lin"), "P4_ST_TT01": ("P1_TIT01", "lin")}

# ----------------------------------------------------------------------------- attack timetable (HAI 21.03)
# (id, test file, start "MM-DD HH:MM", duration s, [(controller, [target points]), ...])
_P = {"P2_AutoSD": "P2_ASD", "P2_SCO": "P2_CO_rpm", "P2_LCV01D": "P3_LCV01D"}
ATTACKS = [
    ("A101", "test1", "07-07 15:35", 192, [("P1-PC", ["P1_B2016"])]),
    ("A102", "test1", "07-07 17:28", 98, [("P1-FC", ["P1_B3005"])]),
    ("A103", "test1", "07-07 18:59", 190, [("P1-LC", ["P1_LCV01D"])]),
    ("A104", "test1", "07-07 20:21", 60, [("P2-SC", ["P2_SCO"])]),
    ("A105", "test1", "07-07 21:03", 89, [("P2-SC", ["P2_AutoSD"])]),
    ("A201", "test2", "07-09 15:47", 83, [("P2-TC", ["P2_VTR02"])]),
    ("A202", "test2", "07-09 17:38", 422, [("P1-PC", ["P1_B2016", "P1_PIT01"])]),
    ("A203", "test2", "07-09 18:59", 17, [("P1-LC", ["P1_LCV01D"])]),
    ("A204", "test2", "07-09 20:10", 259, [("P1-FC", ["P1_B3005", "P1_FT03"])]),
    ("A205", "test2", "07-09 21:15", 123, [("P1-PC", ["P1_B2016"])]),
    ("A206", "test2", "07-09 23:02", 256, [("P1-FC", ["P1_FCV03D", "P1_FT03"])]),
    ("A207", "test2", "07-10 01:08", 68, [("P2-TC", ["P2_VTR01"])]),
    ("A208", "test2", "07-10 01:33", 261, [("P1-LC", ["P1_B3004", "P1_LIT01"])]),
    ("A209", "test2", "07-10 03:03", 159, [("P1-LC", ["P1_B3004"])]),
    ("A210", "test2", "07-10 05:29", 421, [("P1-PC", ["P1_PCV01D", "P1_PIT01"])]),
    ("A211", "test2", "07-10 07:51", 45, [("P2-SC", ["P2_AutoSD"])]),
    ("A212", "test2", "07-10 09:13", 152, [("P2-SC", ["P2_AutoSD", "P2_SIT01"])]),
    ("A213", "test2", "07-10 10:49", 254, [("P1-LC", ["P1_LCV01D", "P1_LIT01"])]),
    ("A214", "test2", "07-10 12:51", 152, [("P1-PC", ["P1_PCV01D"])]),
    ("A215", "test2", "07-10 15:11", 151, [("P2-SC", ["P2_SCO", "P2_SIT01"])]),
    ("A216", "test2", "07-10 15:40", 65, [("P1-FC", ["P1_FCV03D"])]),
    ("A217", "test2", "07-10 16:22", 184, [("P2-TC", ["P2_RTR"])]),
    ("A218", "test2", "07-10 18:21", 99, [("P1-FC", ["P1_FCV03D"])]),
    ("A219", "test2", "07-10 21:25", 119, [("P3-LC", ["P3_LCP01D"])]),
    ("A220", "test2", "07-10 22:56", 119, [("P3-LC", ["P2_LCV01D"])]),
    ("A301", "test3", "07-13 13:51", 132, [("P1-LC", ["P1_LCV01D"]), ("P1-FC", ["P1_B3005"])]),
    ("A302", "test3", "07-13 15:21", 421, [("P1-PC", ["P1_B2016", "P1_PIT01"]), ("P1-FC", ["P1_B3005"])]),
    ("A303", "test3", "07-13 18:11", 189, [("P1-PC", ["P1_PCV01D"]), ("P1-LC", ["P1_LCV01D"])]),
    ("A304", "test3", "07-13 20:53", 106, [("P2-SC", ["P2_AutoSD"]), ("P2-TC", ["P2_VTR01"])]),
    ("A305", "test3", "07-13 21:23", 84, [("P2-SC", ["P2_SCO"]), ("P2-TC", ["P2_VTR02"])]),
    ("A306", "test3", "07-13 23:55", 238, [("P1-PC", ["P1_B2016"]), ("P2-SC", ["P2_AutoSD"])]),
    ("A307", "test3", "07-14 01:51", 110, [("P1-FC", ["P1_FCV03D"]), ("P2-TC", ["P2_VTR01"])]),
    ("A308", "test3", "07-14 03:53", 255, [("P1-LC", ["P1_LCV01D", "P1_LIT01"]), ("P2-SC", ["P2_AutoSD"])]),
    ("A401", "test4", "07-28 12:43", 254, [("P1-PC", ["P1_PCV01D"]), ("P1-LC", ["P1_B3004", "P1_LIT01"])]),
    ("A402", "test4", "07-28 13:45", 262, [("P1-FC", ["P1_B3005", "P1_FT03"]), ("P3-LC", ["P2_LCV01D"])]),
    ("A403", "test4", "07-28 15:57", 263, [("P1-LC", ["P1_B3004", "P1_LIT01"]), ("P3-LC", ["P2_LCV01D"])]),
    ("A404", "test4", "07-28 17:45", 258, [("P2-SC", ["P2_SCO", "P2_SIT01"]), ("P1-LC", ["P1_LCV01D", "P1_LIT01"])]),
    ("A405", "test4", "07-28 20:47", 120, [("P2-SC", ["P2_AutoSD"]), ("P3-LC", ["P2_LCV01D"])]),
    ("A501", "test5", "07-30 11:16", 172, [("P1-PC", ["P1_PCV01D"]), ("P2-TC", ["P2_VTR02"])]),
    ("A502", "test5", "07-30 13:30", 258, [("P1-FC", ["P1_FCV03D", "P1_FT03"]), ("P2-SC", ["P2_SCO"])]),
    ("A503", "test5", "07-30 16:05", 256, [("P1-LC", ["P1_B3004", "P1_LIT01"]), ("P2-SC", ["P2_SCO"])]),
    ("A504", "test5", "07-30 17:45", 120, [("P1-FC", ["P1_FCV03D"]), ("P3-LC", ["P2_LCV01D"])]),
    ("A505", "test5", "07-30 18:38", 203, [("P1-LC", ["P1_B3004"]), ("P2-SC", ["P2_AutoSD"])]),
    ("A506", "test5", "07-30 20:42", 153, [("P2-SC", ["P2_SCO", "P2_SIT01"]), ("P3-LC", ["P2_LCV01D"])]),
    ("A507", "test5", "07-30 23:13", 79, [("P2-SC", ["P2_AutoSD"]), ("P2-TC", ["P2_VTR01"])]),
    ("A508", "test5", "07-31 01:15", 51, [("P1-FC", ["P1_FCV03D"]), ("P1-LC", ["P1_LCV01D"])]),
    ("A509", "test5", "07-31 02:01", 241, [("P1-PC", ["P1_B2016"]), ("P1-PC", ["P1_PCV01D"])]),
    ("A510", "test5", "07-31 09:54", 262, [("P1-LC", ["P1_B3004"]), ("P1-LC", ["P1_LCV01D", "P1_LIT01"])]),
    ("A511", "test5", "07-31 10:40", 120, [("P2-TC", ["P2_RTR"]), ("P3-LC", ["P2_LCV01D"])]),
    ("A512", "test5", "07-31 11:21", 262, [("P1-FC", ["P1_B3005"]), ("P1-FC", ["P1_FCV03D", "P1_FT03"])]),
]


def attack_targets(entry):
    """-> (set of target controllers, set of target points with 21.03 column names)."""
    ctrls, pts = set(), set()
    for ctrl, points in entry[4]:
        ctrls.add(ctrl)
        pts.update(_P.get(p, p) for p in points)
    return ctrls, pts
