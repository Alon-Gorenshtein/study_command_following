"""Central config for the command-following recovery/instability study (MIMIC-IV v3.1, structured).
Independent re-extraction from raw gz; does NOT reuse the sibling study_unexaminable_brain outputs.
"""
from pathlib import Path

DATA = Path("/path/to/mimic-iv-3.1")
HOSP, ICU = DATA / "hosp", DATA / "icu"
PROJ = Path(".")
INT = PROJ / "output" / "intermediate"
TAB = PROJ / "output" / "tables"
FIG = PROJ / "output" / "figures"
for d in (INT, TAB, FIG):
    d.mkdir(parents=True, exist_ok=True)

# --- chartevents itemids (confirmed present + dense in recon) ---
IT = dict(
    gcs_eye=220739, gcs_verbal=223900, gcs_motor=223901,
    rass=228096, code_status=223758,
    pupil_resp_r=227121, pupil_resp_l=227288,
    mech_vent=226260,
)
CHART_ITEMIDS = set(IT.values())

# GCS-motor value -> ordinal score. "Obeys Commands" (=6) defines COMMAND-FOLLOWING.
MOTOR_SCORE = {
    "Obeys Commands": 6, "Localizes Pain": 5, "Flex-withdraws": 4,
    "Abnormal Flexion": 3, "Abnormal extension": 2, "No response": 1, "No Response": 1,
}
EYE_SCORE = {"Spontaneously": 4, "To Speech": 3, "To Pain": 2, "None": 1}
OBEYS = 6  # command-following threshold

# --- inputevents itemids (timestamped infusion intervals) ---
SEDATIVES = {222168: "propofol", 221668: "midazolam", 225150: "dexmedetomidine",
             229420: "dexmedetomidine", 221744: "fentanyl", 225942: "fentanyl",
             225972: "fentanyl_push", 221712: "ketamine", 221385: "lorazepam",
             225156: "pentobarbital"}
NMB = {221555: "cisatracurium", 222062: "vecuronium", 229233: "rocuronium"}
VASOPRESSORS = {221906: "norepinephrine", 222315: "vasopressin", 221749: "phenylephrine",
                221662: "dopamine", 221289: "epinephrine"}
INPUT_ITEMIDS = set(SEDATIVES) | set(NMB) | set(VASOPRESSORS)

# --- ICD phenotype definitions (icd_version-aware); low -> high priority (last write wins) ---
PHENOTYPE_PRIORITY = ["anoxic", "AIS", "TBI", "SDH", "ICH", "SAH"]


def phenotype_masks(df):
    """df has columns icd_code (UPPER, stripped) and icd_version (int). -> dict name->bool Series."""
    c, v = df["icd_code"], df["icd_version"]
    is9, is10 = v == 9, v == 10
    return {
        "SAH":    (is9 & c.str.startswith("430")) | (is10 & c.str.startswith("I60")),
        "ICH":    (is9 & c.str.startswith("431")) | (is10 & c.str.startswith("I61")),
        "SDH":    (is9 & c.str.startswith("432")) | (is10 & c.str.startswith("I62")),
        "AIS":    (is9 & c.str.match(r'^43[34]')) | (is10 & c.str.startswith("I63")),
        "TBI":    (is9 & c.str.match(r'^(80[0-4]|85[0-4])')) | (is10 & c.str.startswith("S06")),
        "anoxic": (is9 & c.str.startswith("3481")) | (is10 & c.str.startswith("G931"))
                  | (is9 & c.str.startswith("3485")) | (is10 & c.str.startswith("G9382")),
    }

# Analysis constants
MIN_MOTOR_EXAMS = 3        # require a trajectory
BASELINE_WINDOW_H = 12     # "not following at baseline" = first motor<6 within first 12h
STABLE_EMERGENCE_H = 24    # sustained = >=24h with all exams at obeys
HORIZONS_H = [24, 72, 168, 336]  # 1,3,7,14 days for CIF reporting
