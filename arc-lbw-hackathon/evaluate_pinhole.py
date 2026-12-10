"""Fit two local pinhole maps without contact labels. Evaluate the first projected overlap."""
import csv
import json
import math
import sqlite3
from collections import Counter
from contextlib import closing

import cv2
import numpy as np
from arc_ball_camera_probe import fit_camera
from audit import ROOT, write_csv
from bat_pad_dual import SEEDS, OUTLINES, follow

T = ROOT / "outputs/tables"
# Marker-frame blade and lead pad outlines in crop coordinates, matched to SEEDS.
CONTROLS = {
 (41,15):([(103,102),(146,106),(145,112),(102,110)],[(138,128),(150,130),(140,180),(129,180)]),
 (41,17):([(140,76),(171,81),(168,85),(143,81)],[(181,113),(194,119),(230,154),(224,163)]),
 (42,15):([(150,125),(156,124),(141,173),(135,173)],[(124,129),(136,130),(134,182),(123,183)]),
 (42,17):([(114,101),(123,101),(119,153),(110,153)],[(132,111),(143,112),(150,167),(138,170)]),
 (53,15):([(163,133),(173,130),(155,181),(148,182)],[(174,131),(188,132),(183,194),(170,194)]),
 (53,17):([(66,110),(74,108),(85,159),(78,160)],[(74,118),(85,117),(97,177),(86,180)]),
 (60,15):([(152,134),(161,132),(147,176),(138,176)],[(163,123),(178,122),(173,177),(161,178)]),
 (60,17):([(80,103),(85,104),(99,149),(94,151)],[(84,109),(96,108),(122,158),(114,162)]),
 (68,15):([(196,129),(204,130),(193,181),(185,182)],[(185,130),(197,131),(188,184),(177,184)]),
 (68,17):([(66,106),(75,106),(80,165),(71,165)],[(89,112),(103,111),(104,173),(92,174)]),
}
def read(name):
    with (T/(name+".csv")).open() as f:
        return list(csv.DictReader(f))

def blobs(im,prev):
    hue=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hue,(100,35,25),(160,255,255))
    diff=cv2.absdiff(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),cv2.cvtColor(prev,cv2.COLOR_BGR2GRAY))
    mask[cv2.dilate(diff,np.ones((3,3),np.uint8))<9]=0
    result=[]
    for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        xy,r=cv2.minEnclosingCircle(c)
        if 1.2<r<10 and cv2.contourArea(c)>=2 and xy[1]>100:
            result.append(np.array(xy))
    return result

def incoming(candidates,sign):
    # Longest consecutive moving blue-ball track. Use no batter/contact locations.
    best=[]
    for i,points in enumerate(candidates):
        for p in points:
            for q in candidates[i+1] if i+1<len(candidates) else []:
                if not 2<(q[0]-p[0])*sign<55 or abs(q[1]-p[1])>30:continue
                path=[(i,p),(i+1,q)]
                for j in range(i+2,len(candidates)):
                    near=[z for z in candidates[j] if 1<(z[0]-path[-1][1][0])*sign<55]
                    if not near:break
                    expected=2*path[-1][1]-path[-2][1]
                    z=min(near,key=lambda a:np.linalg.norm(a-expected))
                    if np.linalg.norm(z-expected)>25:break
                    path.append((j,z))
                if len(path)>len(best):best=path
    return best

def project(p,xyz):
    h=np.c_[xyz,np.ones(len(xyz))]@p.T
    return np.divide(h[:,:2],h[:,2,None],out=np.full((len(h),2),np.nan),where=h[:,2,None]>1e-10)

def view(db,d,k,clip):
    diag=dict(delivery=d,camera=k,status="missing_marker_or_clip",call="UNCERTAIN")
    if not clip or clip["contact_in_file"]!="True":return diag
    m=round(float(clip["average_fps"])*float(clip["contact_video_s"]))
    cap=cv2.VideoCapture(str(ROOT.parent/clip["file"]))
    start=m-19
    if start<0:
        cap.release()
        return diag
    cap.set(cv2.CAP_PROP_POS_FRAMES,start)
    images=[];pts=[]
    for i in range(26):
        ok,img=cap.read()
        if not ok:break
        pts.append(cap.get(cv2.CAP_PROP_POS_MSEC))
        images.append(cv2.resize(img,(640,360),interpolation=cv2.INTER_AREA))
    cap.release()
    if len(images)!=26 or np.any(np.diff(pts)<=0):
        return dict(diag,status="unavailable_video_timing")
    path=incoming([blobs(images[i],images[i-1]) for i in range(1,16)],-1 if k==15 else 1)
    diag["track_points"]=len(path)
    if len(path)<9:return dict(diag,status="short_precontact_track")
    idx=np.array([i+1 for i,_ in path]); uv=np.array([p for _,p in path])
    center=float(clip["clip_start_t_ms"])
    times=center+np.array(pts)
    samples=np.array(db.execute("""SELECT t_ms,avg(x),avg(y),avg(z) FROM samples WHERE delivery=?
      AND t_ms BETWEEN ? AND ? AND is_valid_location=1 GROUP BY t_ms ORDER BY t_ms""",
      (d,times[0]-100,times[-1]+100)).fetchall())
    if len(samples)<8:return dict(diag,status="insufficient_arc_samples")
    xyz=np.column_stack([np.interp(times,samples[:,0],v,left=np.nan,right=np.nan) for v in samples[:,1:].T])
    if not np.isfinite(xyz[np.r_[idx,16:26]]).all():return dict(diag,status="incomplete_arc_track")
    train=idx[:-3];test=idx[-3:]
    p=fit_camera(xyz[train],uv[:-3])
    pred=project(p,xyz)
    error=np.linalg.norm(pred[test]-uv[-3:],axis=1)
    diag["holdout_max_error_px"]=np.max(error)
    if not np.isfinite(pred[16:26]).all() or not np.all(error<=5):
        return dict(diag,status="failed_ball_scale_reprojection")
    key=d,k
    if key in SEEDS:
        blade,pad,_=SEEDS[key]
        if pad is None:pad=np.add(OUTLINES[d],(20,25))
    elif key in CONTROLS:blade,pad=CONTROLS[key]
    else:return dict(diag,status="surface_outlines_unavailable")
    gray=[cv2.cvtColor(im[95:295,160:400],cv2.COLOR_BGR2GRAY) for im in images]
    hits={}
    for name,outline in [('BAT_FIRST',blade),('PAD_FIRST',pad)]:
        track=follow(gray,np.array(outline,np.int32),19)
        for i in range(16,26):
            poly,quality=track[i]
            if quality<.7:return dict(diag,status="surface_track_unreliable")
            dist=cv2.pointPolygonTest(poly.astype(np.int32),tuple(pred[i]-[160,95]),True)
            if dist>=-3:
                hits[name]=start+i
                break
    diag.update(hits)
    if not hits or len(set(hits.values()))<len(hits):return dict(diag,status="no_unique_overlap")
    return dict(diag,status="projected_overlap",call=min(hits,key=hits.get))

def main():
    checks=read("arc_contact_training_checks")
    ids=sorted({int(r["delivery"]) for r in checks})
    clips={(int(r["delivery"]),r["camera"]):r for r in read("video_audit")}
    views=[];calls={}
    with closing(sqlite3.connect((ROOT.parent/"lbw.sqlite").as_uri()+"?mode=ro",uri=True)) as db:
        for d in ids:
            pair=[view(db,d,k,clips.get((d,f"iphone{k}"))) for k in (15,17)]
            views.extend(pair)
            calls[d]=pair[0]["call"] if pair[0]["call"]==pair[1]["call"] else "UNCERTAIN"
    paired=[dict(r,pinhole=calls[int(r["delivery"])]) for r in checks]
    write_csv(T,"pinhole_heldout_views",views)
    write_csv(T,"pinhole_heldout_comparison",paired)
    print(Counter(v["status"] for v in views),Counter(calls.values()))
if __name__=="__main__":main()
