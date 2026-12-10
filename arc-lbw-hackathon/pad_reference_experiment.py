"""Side-on 2D pad proximity and an offline Arc pad/default-bat experiment."""
import csv
import json
import cv2
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from audit import ROOT, write_csv
from compare_arc_trajectory import marker_fits
from live_arc import contact_features
from train_arc_contact import development_folds, load_training_rows

TABLES = ROOT / "outputs/tables"
# Hand outlines on the reference frames in 640 x 360 image coordinates.
PADS = {
    4: (213, 218, [(278,174),(288,171),(325,218),(318,228),(280,193)]),
    12: (208,213, [(262,215),(275,215),(311,259),(304,266),(267,229)]),
    40: (192,193, [(309,200),(320,195),(330,205),(328,262),(316,264)]),
}


def pad_candidates(img, gray, prior, poly):
    mask = cv2.inRange(cv2.cvtColor(img,cv2.COLOR_BGR2HSV),(100,35,25),(160,255,255))
    motion = cv2.dilate(cv2.absdiff(gray,prior),np.ones((3,3),np.uint8))
    mask[motion<9] = 0
    hits = []
    for contour in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        (x,y),radius = cv2.minEnclosingCircle(contour)
        if 175<x<350 and 145<y<270 and 1.2<radius<8 and cv2.contourArea(contour)>=2:
            gap = -cv2.pointPolygonTest(poly,(x,y),True)-radius
            hits.append((gap,x,y,radius))
    return hits


def video_pass():
    images, rows = [], []
    with (TABLES / "video_audit.csv").open() as f:
        clips = list(csv.DictReader(f))
    for d,(lo,hi,outline) in PADS.items():
        clip = next(r for r in clips if r["delivery"] == str(d) and r["camera"] == "iphone17")
        cap = cv2.VideoCapture(str(ROOT.parent / clip["file"]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, lo-5)
        poly = np.array(outline, np.int32)
        tiles = []
        prior = None
        for frame in range(lo-5, hi+5):
            ok, raw = cap.read()
            if not ok:
                raise ValueError((d,frame))
            img = cv2.resize(raw,(640,360),interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
            if prior is None:
                prior = gray
                continue
            hits = pad_candidates(img, gray, prior, poly)
            prior = gray
            cv2.polylines(img,[poly],True,(0,200,255),1)
            for gap,x,y,radius in hits:
                cv2.circle(img,(round(x),round(y)),round(radius)+1,(30,30,255),1)
            rows.append(dict(delivery=d,frame=frame,candidates=len(hits),
                             min_edge_gap_px=round(min(hits)[0],2) if hits else None,
                             in_reference_bracket=lo<=frame<=hi))
            crop=img[140:278,170:355].copy()
            cv2.putText(crop,f"{d} / {frame}",(3,15),0,.45,(255,255,255),1)
            tiles.append(crop)
        cap.release()
        while len(tiles)<15:
            tiles.append(np.zeros_like(tiles[0]))
        images.extend(np.hstack(tiles[i:i+5]) for i in range(0,15,5))
    cv2.imwrite(str(ROOT/"outputs/figures/pad_reference_views.jpg"),np.vstack(images))
    write_csv(TABLES,"pad_cv_proximity",rows)


def main():
    video_pass()
    training = load_training_rows()
    refs = {}
    records = {r["delivery_id"]:r for r in map(json.loads,(ROOT/"outputs/arc_ball_only_input.jsonl").read_text().splitlines())}
    with (TABLES/"delivery_quality.csv").open() as f:
        for r in csv.DictReader(f):
            d=int(r["delivery"])
            if d in PADS:
                refs[d]=dict(delivery=d,record=records[r["delivery_id"]])
    fits=marker_fits(training+list(refs.values()),json.loads((ROOT/"config.json").read_text()))
    def vector(row):
        base=contact_features(row["record"])
        if base is None:
            return None
        fit=fits[row["delivery"]]
        keys=("pre_speed_m_s","post_speed_m_s","speed_change_m_s","direction_change_deg")
        return base+[fit.get(k,np.nan) if fit["trajectory_status"]=="supported_heuristic" else np.nan for k in keys]
    def fit_model(rows):
        usable=[(vector(r),r["actual"]) for r in rows if vector(r) is not None]
        x,y=zip(*usable)
        if len(set(y))<2:
            return None
        return make_pipeline(SimpleImputer(strategy="median",add_indicator=True),StandardScaler(),
                             LogisticRegression(class_weight="balanced")).fit(x,y)
    def predict(model,row):
        v=vector(row)
        if model is None:
            return dict(pad_score=None,call="UNSCORABLE",reason="one_class_training_fold")
        score=float(model.predict_proba([v])[0,1]) if v is not None else None
        pad=score is not None and score>=.65
        return dict(pad_score=score,call="PAD_FIRST" if pad else "BAT_FIRST",
                    reason="pad_threshold" if pad else "default_missing_inputs" if score is None else "default_below_pad_threshold")
    checks=[]
    for protocol,fold,tr,val in development_folds(training):
        model=fit_model(tr)
        for r in val:
            checks.append(dict(protocol=protocol,fold=fold,delivery=r["delivery"],actual=r["actual"],**predict(model,r)))
    write_csv(TABLES,"pad_default_bat_checks",checks)
    model=fit_model([r for r in training if r["delivery"] not in refs])
    write_csv(TABLES,"pad_reference_arc", [dict(delivery=d,disputed=d==40,**r["record"],**fits[d],**predict(model,r)) for d,r in refs.items()])
    from collections import Counter
    for protocol in sorted({r["protocol"] for r in checks}):
        print(protocol,Counter((r["actual"],r["call"]) for r in checks if r["protocol"]==protocol))

if __name__=="__main__":
    main()
