"""Summarise Arc-marker fits for every reviewer-labelled delivery."""
import csv
import json
from collections import defaultdict
from statistics import median
from compare_arc_trajectory import marker_fits
from audit import ROOT, write_csv

tables = ROOT / "outputs/tables"
def read(name):
    with (tables / (name + ".csv")).open() as source:
        return list(csv.DictReader(source))

labels = [r for r in read("reviewer_contact_labels") if r["reviewer_first_contact"] in {"BAT_FIRST","PAD_FIRST"}]
sessions = {r["delivery"]:r["session_id"] for r in read("delivery_quality")}
classes = defaultdict(set)
for r in labels:
    classes[sessions[r["delivery"]]].add(r["reviewer_first_contact"])
ids = [{"delivery":int(r["delivery"])} for r in labels]
config = json.loads((ROOT/"config.json").read_text())
fits = marker_fits(ids,config)
short = marker_fits(ids,{**config,"fit_widths_ms":[45]})
records = []
for r in labels:
    d = int(r["delivery"])
    fit = fits[d]
    records.append(dict(delivery=d,label=r["reviewer_first_contact"],disputed=r["reviewer_disagreement"]=="True",
                        session=sessions[str(d)],mixed=len(classes[sessions[str(d)]])>1,status=fit["trajectory_status"],
                        speed45=short[d].get("speed_change_m_s"),angle45=short[d].get("direction_change_deg"),
                        speed75=fit.get("speed_change_m_s") if fit.get("fit_window_ms")==75 else None,
                        angle75=fit.get("direction_change_deg") if fit.get("fit_window_ms")==75 else None))
write_csv(tables,"reviewer_arc_marker_changes",records)
for scope,subset in [('all',records),('undisputed',[r for r in records if not r['disputed']]),('mixed undisputed',[r for r in records if r['mixed'] and not r['disputed']])]:
    for label in ('BAT_FIRST','PAD_FIRST'):
        group=[r for r in subset if r['label']==label]
        passed=[r for r in group if r['status']=='supported_heuristic']
        print(scope,label,len(passed),len(group),[(k,tuple(round(fn([r[k] for r in passed]),1) for fn in (min,median,max))) for k in ('speed45','angle45','speed75','angle75')])
print('disputed',[r for r in records if r['disputed']])
