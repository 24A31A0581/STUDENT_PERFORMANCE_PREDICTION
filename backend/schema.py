"""Input schema (labels follow the UCI data dictionary) shared by API + UI."""
from core import TIER_RAW_INPUTS

YN = ["no", "yes"]
def sel(name, label, options, default, group, hint=""):
    return {"name": name, "label": label, "kind": "select", "options": options, "default": default, "group": group, "hint": hint}
def num(name, label, lo, hi, default, group, hint="", step=1):
    return {"name": name, "label": label, "kind": "number", "min": lo, "max": hi, "default": default, "step": step, "group": group, "hint": hint}

FIELDS = [
    sel("subject", "Subject", ["math", "portuguese"], "math", "Course"),
    sel("school", "School", ["GP", "MS"], "GP", "Background", "Gabriel Pereira / Mousinho da Silveira"),
    sel("sex", "Sex", ["F", "M"], "F", "Background"),
    num("age", "Age", 15, 22, 17, "Background"),
    sel("address", "Home area", ["U", "R"], "U", "Background", "Urban / Rural"),
    sel("famsize", "Family size", ["LE3", "GT3"], "GT3", "Family", "≤3 or >3 members"),
    sel("Pstatus", "Parents' status", ["T", "A"], "T", "Family", "Together / Apart"),
    num("Medu", "Mother's education", 0, 4, 2, "Family", "0 none … 4 higher education"),
    num("Fedu", "Father's education", 0, 4, 2, "Family", "0 none … 4 higher education"),
    sel("Mjob", "Mother's job", ["at_home", "health", "other", "services", "teacher"], "other", "Family"),
    sel("Fjob", "Father's job", ["at_home", "health", "other", "services", "teacher"], "other", "Family"),
    sel("guardian", "Guardian", ["mother", "father", "other"], "mother", "Family"),
    sel("reason", "Reason for choosing school", ["course", "home", "other", "reputation"], "course", "School"),
    num("traveltime", "Travel time to school", 1, 4, 1, "School", "1:<15m 2:15-30m 3:30-60m 4:>1h"),
    num("studytime", "Weekly study time", 1, 4, 2, "Habits", "1:<2h 2:2-5h 3:5-10h 4:>10h"),
    num("failures", "Past class failures", 0, 3, 0, "School", "3 means 3 or more"),
    sel("schoolsup", "Extra school support", YN, "no", "Support"),
    sel("famsup", "Family educational support", YN, "yes", "Support"),
    sel("paid", "Extra paid classes", YN, "no", "Support"),
    sel("activities", "Extra-curricular activities", YN, "no", "Habits"),
    sel("nursery", "Attended nursery school", YN, "yes", "Background"),
    sel("higher", "Wants higher education", YN, "yes", "Habits"),
    sel("internet", "Internet at home", YN, "yes", "Habits"),
    sel("romantic", "In a relationship", YN, "no", "Habits"),
    num("famrel", "Family relationship quality", 1, 5, 4, "Habits", "1 very bad … 5 excellent"),
    num("freetime", "Free time after school", 1, 5, 3, "Habits"),
    num("goout", "Going out with friends", 1, 5, 3, "Habits"),
    num("Dalc", "Workday alcohol", 1, 5, 1, "Habits"),
    num("Walc", "Weekend alcohol", 1, 5, 2, "Habits"),
    num("health", "Current health status", 1, 5, 4, "Habits"),
    num("absences", "Absences so far", 0, 93, 4, "Progress", "School absences recorded to date"),
    num("G1", "Period-1 grade (G1)", 0, 20, 11, "Progress", "0-20"),
    num("G2", "Period-2 grade (G2)", 0, 20, 11, "Progress", "0-20"),
]
BY_NAME = {f["name"]: f for f in FIELDS}
for f in FIELDS:
    f["first_tier"] = next(t for t in ("T0", "T1", "T2") if f["name"] in TIER_RAW_INPUTS[t])


def validate(stage: str, features: dict) -> tuple[dict, list[str]]:
    """Return (clean row for the tier, list of error strings)."""
    errs, row = [], {}
    for name in TIER_RAW_INPUTS[stage]:
        f = BY_NAME[name]
        v = features.get(name, f["default"])
        if f["kind"] == "select":
            if v not in f["options"]:
                errs.append(f"{name}: must be one of {f['options']}")
            row[name] = v
        else:
            try:
                x = float(v)
            except (TypeError, ValueError):
                errs.append(f"{name}: must be a number"); continue
            if not (f["min"] <= x <= f["max"]) or x != int(x):
                errs.append(f"{name}: must be an integer in [{f['min']}, {f['max']}]")
            row[name] = int(x)
    return row, errs
