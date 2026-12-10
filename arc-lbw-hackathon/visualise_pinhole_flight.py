"""Visualise delivery 12 in a virtual camera and check local projections on both phones."""
import json
import sqlite3
from contextlib import closing

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from arc_ball_camera_probe import fit_camera
from audit import ROOT
from video_validation import read_csv

OUT = ROOT / "outputs"
FIG = OUT / "figures"


def virtual_uv(points):
    eye = np.array([9., 8., 20.])
    forward = np.array([10., 1., 0.]) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 1., 0.])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    delta = points - eye
    return 800 * (delta @ np.stack([right, down]).T) / (delta @ forward)[:, None] + [480, 180]


def main():
    with closing(sqlite3.connect((ROOT.parent/"lbw.sqlite").as_uri()+"?mode=ro", uri=True)) as db:
        data = np.array(db.execute("""SELECT idx,t_ms,x,y,z FROM samples WHERE delivery=12
            AND idx >= (SELECT release_index FROM deliveries WHERE delivery=12)
            AND is_valid_location=1 ORDER BY idx""").fetchall())
        events = json.loads(db.execute("SELECT events FROM deliveries WHERE delivery=12").fetchone()[0])
    pixels = virtual_uv(data[:, 2:])
    base = Image.new("RGB", (960, 340), "#102231")
    draw = ImageDraw.Draw(base)
    for x in range(0, 22, 2):
        line = virtual_uv(np.array([[x,0,-4],[x,0,2]]))
        draw.line(list(map(tuple,line)), fill="#385267")
    for z in range(-4,3):
        draw.line(list(map(tuple,virtual_uv(np.array([[0,0,z],[20,0,z]])))), fill="#385267")
    draw.text((18,15),"Delivery 12  |  Arc positions projected into a virtual pinhole camera",fill="white")
    draw.text((18,37),"From release to the last recorded position. Labels mark Arc events.",fill="white")
    ts = (data[:,1]-data[0,1])/1000
    images = []
    for t in np.append(np.arange(0,ts[-1],.05),ts[-1]):
        n = np.searchsorted(ts,t,side="right")
        im = base.copy()
        d = ImageDraw.Draw(im)
        if n>1:
            d.line(list(map(tuple,pixels[:n])),fill="#5cdac9",width=3)
        for ev in events:
            idx = np.flatnonzero(data[:n,0]==ev["point"])
            if len(idx) and ev["type"] in ("release","bounce","contact"):
                x,y=pixels[idx[0]]
                d.text((x-12,y+(10 if ev["type"]=="bounce" else -18)),ev["type"],fill="white")
        x,y=pixels[n-1]
        d.ellipse((x-4,y-4,x+4,y+4),fill="#ffb84d")
        d.text((18,309),f"{t:.2f} s since release",fill="white")
        images.append(im)
    images[0].save(FIG/"delivery12_pinhole_flight.gif",save_all=True,append_images=images[1:],duration=50,loop=0)
    pairs = read_csv(OUT/"tables/delivery_12_arc_camera_pairs.csv")
    clips = read_csv(OUT/"tables/video_audit.csv")
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,cam in zip(axes,("iphone15","iphone17")):
        r=[v for v in pairs if v["camera"]==cam]
        xyz=np.array([json.loads(v["paired_arc_point_m"]) for v in r])
        uv=np.array([[float(v["pixel_u"]),float(v["pixel_v"])] for v in r])
        train=np.array([v["fit_role"]=="train" for v in r])
        P=fit_camera(xyz[train],uv[train])
        proj=np.c_[xyz,np.ones(len(r))]@P.T
        pred=proj[:,:2]/proj[:,2:]
        path=next(v["file"] for v in clips if v["delivery"]=="12" and v["camera"]==cam)
        cap=cv2.VideoCapture(str(ROOT.parent/path))
        cap.set(cv2.CAP_PROP_POS_FRAMES,211)
        ok,img=cap.read()
        cap.release()
        if not ok: raise RuntimeError(path)
        ax.imshow(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
        ax.plot(*pred.T,'o--',color='orange',ms=3,label="Pinhole projection")
        ax.plot(*uv.T,'.-',color='cyan',label="Observed ball centres")
        ax.scatter(*uv[13],s=100,facecolors='none',edgecolors='white',label="Observed at frame 211")
        ax.set_xlim(min(uv[:,0].min(),pred[:,0].min())-80,max(uv[:,0].max(),pred[:,0].max())+85)
        ax.set_ylim(1000,390)
        ax.set_title(cam+"  |  frames 198–213")
        ax.axis('off')
        ax.legend(fontsize=8,loc='upper left')
        print(cam, np.sqrt(np.mean(np.sum((pred[12:]-uv[12:])**2,axis=1))))
    fig.suptitle("Delivery 12   |   Bounce, approach and deflection at the front pad")
    fig.tight_layout()
    fig.savefig(FIG/"delivery12_pinhole_contact.png",dpi=140,bbox_inches="tight")

if __name__=="__main__":
    main()
