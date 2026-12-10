"""Compare Arc position fits at side-on video flags under two local timing assumptions."""
import csv
import json
import sqlite3
from contextlib import closing

import numpy as np
from audit import ROOT, write_csv
from native_review import frame_elapsed_s
from prototype import contiguous, trajectory

FLAGS = {4: [(215, "pad")], 12: [(211, "pad")], 38: [(206, "blade"), (207, "pad")]}
FLAGS.update({d: [(frame, "blade_and_pad")] for d, frame in
              [(46, 192), (49, 192), (57, 197), (58, 209), (69, 7455)]})
TABLES = ROOT / "outputs/tables"


def main():
    config = json.loads((ROOT/"config.json").read_text())
    with (TABLES/"video_audit.csv").open() as f:
        clips = {int(r["delivery"]): r for r in csv.DictReader(f) if r["camera"] == "iphone17"}
    with (TABLES/"video_sync_landmarks.csv").open() as f:
        bounce = {int(r["delivery"]): r for r in csv.DictReader(f) if r["camera"] == "iphone17"}
    rows = []
    with closing(sqlite3.connect((ROOT/config["database"]).resolve().as_uri()+"?mode=ro",uri=True)) as db:
        for d, flags in FLAGS.items():
            clip = clips[d]
            pts = frame_elapsed_s(ROOT.parent/clip["file"])
            contact, tag = db.execute("SELECT s.t_ms,s.tag FROM deliveries d JOIN samples s ON s.delivery=d.delivery AND s.idx=d.contact_index WHERE d.delivery=?", (d,)).fetchone()
            positions = {}
            for t,x,y,z in db.execute("SELECT t_ms,x,y,z FROM samples WHERE delivery=? AND tag=? AND is_valid_location=1 ORDER BY t_ms,idx",(d,tag)):
                positions.setdefault(t,(x,y,z))
            alignments = [("metadata", 0)]
            landmark = bounce.get(d)
            if landmark and landmark.get("video_minus_tracker_min_ms"):
                correction = -np.mean([float(landmark[k]) for k in ("video_minus_tracker_min_ms","video_minus_tracker_max_ms")])
                alignments.append(("tracker_bounce_midpoint", correction))
            for frame,surface in flags:
                for basis,shift in alignments:
                    offset = 1000*(pts[frame]-float(clip["contact_video_s"]))+shift
                    centre = contact+offset
                    times = np.array(sorted(set(positions)|{centre}))
                    segment = next(s for s in contiguous(times,config["gap_ms"]) if s[0]<=times.searchsorted(centre)<=s[-1])
                    times = times[segment]
                    xyz = np.array([positions.get(t,(np.nan,)*3) for t in times])
                    fits,status = trajectory(times-centre,xyz,np.isfinite(xyz).all(axis=1),config["fit_widths_ms"],config["fit_guard_ms"],config["fit_minimum_points"],config["position_error_m"])
                    for fit in [f[0] for f in fits] or [{}]:
                        rows.append(dict(delivery=d,frame=frame,visual_overlap=surface,clock_basis=basis,offset_from_contact_marker_ms=offset,status=status,**fit))
    write_csv(TABLES,"arc_video_frame_trajectory",rows)

if __name__=="__main__":
    main()
