"""Screen pitch markings near the wicket on the held-out clips."""
import cv2
import numpy as np
from audit import ROOT,write_csv
from video_validation import read_csv
from stump_crease_calibration import stump_plane_probe
T=ROOT/'outputs/tables'
stump_plane_probe(T)
checks=read_csv(T/'arc_contact_training_checks.csv')
ids=sorted({int(r['delivery']) for r in checks})
clips={(int(r['delivery']),r['camera']):r for r in read_csv(T/'video_audit.csv')}
rows=[]
tiles=[]
for d in ids:
    for cam in ('iphone15','iphone17'):
        clip=clips.get((d,cam))
        tile=np.zeros((120,216,3),np.uint8)
        count=0
        ok=False
        if clip:
            cap=cv2.VideoCapture(str(ROOT.parent/clip['file']))
            cap.set(cv2.CAP_PROP_POS_FRAMES,80)
            ok,im=cap.read()
            cap.release()
            if ok:
                im=cv2.resize(im,(640,360))
                hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
                turf=cv2.inRange(hsv,(24,45,30),(95,255,255))
                near=cv2.dilate(turf,np.ones((11,11),np.uint8))
                pale=cv2.inRange(hsv,(0,0,100),(179,75,255))
                lines=cv2.HoughLinesP(pale & near,1,np.pi/180,30,minLineLength=35,maxLineGap=8)
                for x,y,u,v in ([] if lines is None else lines.reshape(-1,4)):
                    if min(y,v)>165 and abs(v-y)<abs(u-x)*1.5:
                        count+=1
                        cv2.line(im,(x,y),(u,v),(0,160,255),1)
                tile=cv2.resize(im,(216,120))
        cv2.putText(tile,f'{d} {cam}',(2,12),0,.35,(0,0,255),1)
        tiles.append(tile)
        rows.append(dict(delivery=d,camera=cam,frame80_decoded=ok,candidate_segments=count))
while len(tiles)%8:tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(str(ROOT/'outputs/figures/heldout_crease_screen.jpg'),np.vstack([np.hstack(tiles[i:i+8]) for i in range(0,len(tiles),8)]))
write_csv(T,'heldout_crease_screen',rows)
print(len(rows),sum(r['frame80_decoded'] for r in rows),sum(r['candidate_segments']>0 for r in rows))

