"""The label sheet of the sample of Top-1 errors (README, Section 2.5): fields, allowed values, the derived fields and the
precedence rule that assigns one primary cause. Shared by the sample labels (results/labels_agent.csv), the blank sheet of
the cross-check (results/labels_human.csv), the cross-check page and agreement.py.

A = the query vehicle, B = the vehicle of the wrong top-1 sighting, C = the best-ranked correct sighting.
"""
import csv

TYPES = ("sedan", "suv", "pickup", "van", "truck", "bus", "other", "unclear")
COLOURS = ("white", "black", "silver_grey", "red", "blue", "other", "unclear")
OCCLUSION = ("none", "partial", "heavy")
YES_NO = ("yes", "no")
VIEWS = ("front", "rear", "side", "unclear")

# (field, allowed values, question shown on the sheet)
FIELDS = (
    ("type_a", TYPES, "Vehicle type of A (query vehicle)"),
    ("type_b", TYPES, "Vehicle type of B (wrong top-1 sighting)"),
    ("colour_a", COLOURS, "Colour of A"),
    ("colour_b", COLOURS, "Colour of B"),
    ("similarity", ("1", "2", "3", "unclear"),
     "Similarity of A and B: 1 = same type and colour, looks like the same model; 2 = same type and colour; "
     "3 = type or colour differ; unclear = cannot be compared"),
    ("occlusion_query", OCCLUSION, "Occlusion of the query crop"),
    ("occlusion_wrong", OCCLUSION, "Occlusion of the wrong sighting"),
    ("occlusion_correct", OCCLUSION, "Occlusion of the best correct sighting"),
    ("truncated_query", YES_NO, "Query vehicle cut off by the image border (about a quarter or more)"),
    ("truncated_wrong", YES_NO, "Wrong sighting cut off by the image border"),
    ("truncated_correct", YES_NO, "Best correct sighting cut off by the image border"),
    ("small_blurred_query", YES_NO, "Query crop too small or blurred to see details (lights, grille, badges)"),
    ("small_blurred_wrong", YES_NO, "Wrong sighting too small or blurred"),
    ("small_blurred_correct", YES_NO, "Best correct sighting too small or blurred"),
    ("view_query", VIEWS, "Side of the vehicle seen in the query crop"),
    ("view_wrong", VIEWS, "Side of the vehicle seen in the wrong sighting"),
    ("view_correct", VIEWS, "Side of the vehicle seen in the best correct sighting"),
    ("crop_problem", ("none", "other_vehicle", "merged"),
     "Crop problem: other_vehicle = another vehicle dominates one of the three crops; merged = the crops of one sighting "
     "show two different vehicles (the tracker merged them)"),
    ("gt_doubt", YES_NO, "GT doubt: A and B look like the same vehicle although B carries another GT id or no GT label"),
)
FIELD_NAMES = tuple(f[0] for f in FIELDS)

# definitions and conventions of the sheet (README, Section 2.5), shown on the cross-check page
DEFINITIONS = (
    ("Type", "sedan includes hatchbacks, coupes and estates; SUV includes crossovers; van includes minivans; truck: box, "
             "delivery and other commercial trucks; unclear when the crops do not show it."),
    ("Colour", "the main body colour."),
    ("Similarity", "1: same type and colour and the same model as far as visible (matching body shape: roofline, lights, grille "
                   "or tailgate); 2: same type and colour with a different or unverifiable shape; 3: type or colour differ; "
                   "unclear: A and B cannot be compared."),
    ("Occlusion", "partial: less than about half of the vehicle hidden by another object; heavy: about half or more hidden. "
                  "A sighting (B, C) is judged from its thumbnail and its 4 embedding crops together: the state of most of them."),
    ("Truncated", "about a quarter or more of the vehicle cut off by the image border."),
    ("Too small or blurred", "in the largest crop shown, lights, grille or badges cannot be made out."),
    ("View", "the side that dominates the main crop (query crop or thumbnail): front (the front is visible, including oblique "
             "front views), rear likewise, side (neither front nor rear clearly visible), unclear."),
    ("Crop problem", "other_vehicle: another vehicle covers a larger part of the main crop than the vehicle of interest; "
                     "merged: at least one of the shown crops of B or C shows a different vehicle than the others."),
    ("GT doubt", "yes when A and B show the same model and colour, the crops allow comparing details beyond the body shape "
                 "(wheels, lights, accessories, markings, damage) and none of them differs; when the views or the resolution "
                 "do not allow such a comparison, no."),
)
ALLOWED = {f[0]: f[1] for f in FIELDS}

# primary causes in the order of precedence: the first that applies is the primary cause
CAUSES = (
    ("gt_doubt", "GT doubt", "gt_doubt = yes"),
    ("crop_problem", "Crop problem", "crop_problem is other_vehicle or merged"),
    ("heavy_occlusion", "Heavy occlusion", "the query, wrong or best correct crop is heavily occluded"),
    ("poor_crop", "Truncated, small or blurred crop", "one of the three crops is truncated, or too small or blurred"),
    ("viewpoint", "Viewpoint change", "the query and the best correct sighting show different sides (both known)"),
    ("look_alike", "Look-alike", "similarity 1 or 2: B has the type and colour of A"),
    ("other", "Other", "none of the above"),
)
CAUSE_NAMES = tuple(c[0] for c in CAUSES)
DERIVED = ("viewpoint_same", "primary_cause")

# columns of both label sheets: identification (filled for every case), the fields, the derived fields, a note
ID_COLUMNS = ("case_id", "query", "query_camera", "query_vehicle", "wrong_sighting", "wrong_label", "correct_sighting")
COLUMNS = ID_COLUMNS + FIELD_NAMES + DERIVED + ("note",)


def viewpoint_same(r):
    a, c = r["view_query"], r["view_correct"]
    if "unclear" in (a, c):
        return "unclear"
    return "yes" if a == c else "no"


def primary_cause(r):
    """The first cause of CAUSES that applies to the fields of row r."""
    crops = ("query", "wrong", "correct")
    if r["gt_doubt"] == "yes":
        return "gt_doubt"
    if r["crop_problem"] != "none":
        return "crop_problem"
    if any(r[f"occlusion_{c}"] == "heavy" for c in crops):
        return "heavy_occlusion"
    if any(r[f"truncated_{c}"] == "yes" or r[f"small_blurred_{c}"] == "yes" for c in crops):
        return "poor_crop"
    if viewpoint_same(r) == "no":
        return "viewpoint"
    if r["similarity"] in ("1", "2"):
        return "look_alike"
    return "other"


def check_row(r):
    """ValueError unless every field of row r holds an allowed value."""
    bad = {f: r.get(f) for f in FIELD_NAMES if r.get(f) not in ALLOWED[f]}
    if bad:
        raise ValueError(f"case {r.get('case_id')}: values not on the sheet: {bad}")


def is_blank(r):
    return all(not (r.get(f) or "").strip() for f in FIELD_NAMES)


def complete(r):
    """Row r with every field checked and the derived fields recomputed."""
    check_row(r)
    return dict(r, viewpoint_same=viewpoint_same(r), primary_cause=primary_cause(r))


def read_sheet(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"{path}: columns differ from the label sheet: {reader.fieldnames}")
        rows = list(reader)
    if any(None in r for r in rows):
        raise ValueError(f"{path}: a row has more cells than the header")
    return rows


def write_sheet(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in COLUMNS})
