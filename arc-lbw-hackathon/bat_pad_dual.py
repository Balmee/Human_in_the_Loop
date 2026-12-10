"""Seeded blade tracking and image-plane ball overlap in six selected deliveries."""
import csv
import cv2
import numpy as np
from audit import ROOT,write_csv
from bat_first_pad_check import OUTLINES

T=ROOT/'outputs/tables'
F=ROOT/'outputs/figures'
# Blade and front pad polygons at marker frame, plus visible ball centre.
# Coordinates local to 640x360 image crop at (160,95).
SEEDS={
(38,15):([(98,134),(102,136),(86,190),(78,189)],[(110,129),(124,131),(109,186),(96,185)],(106,155)),
(38,17):([(62,114),(69,114),(73,155),(64,156)],None,(69,130)),
(46,15):([(153,135),(158,133),(139,178),(128,182)],[(159,130),(177,130),(176,186),(158,188)],(171,182)),
(46,17):([(86,117),(93,115),(99,159),(91,160)],None,(95,157)),
(49,15):([(188,139),(197,136),(184,194),(172,194)],[(199,134),(208,134),(195,197),(184,198)],(195,163)),
(49,17):([(57,116),(63,116),(79,164),(71,165)],None,(71,141)),
(57,15):([(184,137),(191,134),(179,187),(167,187)],[(190,135),(203,137),(191,191),(178,193)],(189,151)),
(57,17):([(76,117),(84,117),(90,159),(82,159)],None,(85,140)),
(58,15):([(173,115),(181,115),(155,165),(144,165)],[(168,130),(184,131),(182,193),(166,193)],(180,132)),
(58,17):([(64,92),(69,92),(80,111),(75,113)],None,(83,107)),
(69,15):([(165,135),(173,136),(153,189),(144,188)],[(176,132),(191,137),(169,191),(155,188)],(181,180)),
(69,17):([(88,118),(96,117),(101,171),(92,173)],None,(91,164)),
}


def follow(gray, poly, mid):
    # Register the local blade patch against its marker-frame appearance.
    x,y,w,h=cv2.boundingRect(poly)
    template=gray[mid][y:y+h,x:x+w]
    out=[]
    for im in gray:
        left,top=max(0,x-20),max(0,y-20)
        search=im[top:y+h+20,left:x+w+20]
        _,quality,_,(dx,dy)=cv2.minMaxLoc(cv2.matchTemplate(search,template,cv2.TM_CCOEFF_NORMED))
        out.append((poly+[left+dx-x,top+dy-y],quality))
    return out


def run():
    rows=[]; sheets={}
    with (T/'video_impact_frames.csv').open() as f: clips=list(csv.DictReader(f))
    for (d,k),(blade,pad,seed) in SEEDS.items():
        r=next(r for r in clips if int(r['delivery'])==d and r['camera']==f'iphone{k}')
        m=int(r['contact_marker_frame_estimate_0_based'])
        cap=cv2.VideoCapture(str(ROOT.parent/r['file']))
        cap.set(cv2.CAP_PROP_POS_FRAMES,m-7)
        images=[]
        for n in range(14):
            ok,img=cap.read()
            if not ok: raise ValueError((d,k,n))
            images.append(cv2.resize(img,(640,360),interpolation=cv2.INTER_AREA)[95:295,160:400].copy())
        cap.release()
        gray=[cv2.cvtColor(i,cv2.COLOR_BGR2GRAY) for i in images]
        tracks=follow(gray,np.array(blade,np.int32),7)
        # Preserve the side-on pad detector's static outline.
        pad=np.array(pad if pad else np.add(OUTLINES[d],(20,25)),np.int32)
        balls={}
        for indices in (range(7,14),range(6,0,-1)):
            last=np.array(seed);velocity=np.zeros(2); misses=0
            for i in indices:
                mask=cv2.inRange(cv2.cvtColor(images[i],cv2.COLOR_BGR2HSV),(100,35,25),(160,255,255))
                mask[cv2.dilate(cv2.absdiff(gray[i],gray[i-1]),np.ones((3,3),np.uint8))<9]=0
                options=[]
                for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
                    xy,rad=cv2.minEnclosingCircle(c)
                    delta=np.linalg.norm(np.array(xy)-(last+velocity*(misses+1)))
                    if 1.2<rad<8 and cv2.contourArea(c)>=2 and delta<(7 if i==7 else 36):
                        options.append((delta,xy,rad))
                if options:
                    _,xy,rad=min(options)
                    pos=np.array(xy);velocity=(pos-last)/(misses+1);last=pos;misses=0
                    balls[i]=(xy,rad)
                else: misses+=1
        tiles=[]
        for i in range(1,14):
            img=images[i];poly,q=tracks[i];poly=poly.astype(np.int32)
            cv2.polylines(img,[poly],True,(255,220,0),1);cv2.polylines(img,[pad],True,(0,220,255),1)
            bg=pg=None
            if i in balls:
                xy,rad=balls[i]
                bg=-cv2.pointPolygonTest(poly,xy,True)-rad
                pg=-cv2.pointPolygonTest(pad,xy,True)-rad
                cv2.circle(img,tuple(np.rint(xy).astype(int)),round(rad)+1,(0,0,255),1)
            rows.append(dict(delivery=d,camera=k,frame=m+i-7,blade_match=round(q,3),blade_gap_px=bg,pad_gap_px=pg))
            x=max(0,min(120,int(seed[0])-60))
            tile=img[70:200,x:x+120].copy()
            cv2.putText(tile,f'{d}/{k}/{m+i-7}',(2,14),0,.38,(255,255,255),1);tiles.append(tile)
        sheets[d]=sheets.get(d,[])+[np.hstack(tiles)]
    for d,tiles in sheets.items():
        cv2.imwrite(str(F/f'bat_pad_dual_{d}.jpg'),np.vstack(tiles))
    write_csv(T,'bat_pad_dual_frames',rows)
    for d,k in SEEDS:
        sub=[r for r in rows if (r['delivery'],r['camera'])==(d,k)]
        print(d,k,[(r['frame'],round(r['blade_gap_px'],1),round(r['pad_gap_px'],1)) for r in sub if r['blade_gap_px'] is not None and min(r['blade_gap_px'],r['pad_gap_px'])<=1])
if __name__=='__main__':run()
