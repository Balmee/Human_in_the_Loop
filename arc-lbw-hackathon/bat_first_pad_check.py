"""Paired side-on pad flags around the Arc marker in reviewer bat-first deliveries."""
import csv
import cv2
import numpy as np
from pad_reference_experiment import TABLES, ROOT, PADS, pad_candidates, write_csv

# Manual lead-pad outlines in each 220x170 reference crop at image offset (180,120).
OUTLINES = {
 38:[(47,83),(58,84),(67,99),(68,131),(60,135),(51,106)],
 46:[(70,82),(79,81),(91,97),(91,143),(83,146),(73,111)],
 49:[(50,88),(60,87),(69,104),(73,148),(64,152),(55,121)],
 51:[(56,90),(65,90),(80,114),(86,145),(78,148),(62,116)],
 52:[(128,85),(137,84),(144,105),(138,143),(130,145),(130,110)],
 54:[(65,91),(73,88),(86,103),(95,148),(85,151),(72,123)],
 57:[(65,86),(75,87),(85,109),(87,149),(79,153),(69,125)],
 58:[(53,87),(66,84),(74,103),(70,149),(61,152),(55,118)],
 59:[(58,92),(67,89),(78,108),(87,145),(79,149),(64,119)],
 62:[(61,93),(69,91),(84,113),(96,145),(88,148),(68,118)],
 63:[(57,89),(65,87),(78,109),(82,145),(74,148),(61,113)],
 66:[(89,89),(98,87),(109,108),(116,144),(106,148),(94,120)],
 69:[(69,91),(79,89),(91,111),(99,146),(90,149),(74,117)],
}

def read(name):
    with (TABLES/name).open() as f:
        return list(csv.DictReader(f))

def main():
    clips={int(r['delivery']):r for r in read('video_impact_frames.csv') if r['camera']=='iphone17'}
    frames,summary,boards=[],[],[]
    for label in read('reviewer_contact_labels.csv'):
        if label['reviewer_first_contact']!='BAT_FIRST':
            continue
        d=int(label['delivery'])
        row=clips[d]
        m=int(row['contact_marker_frame_estimate_0_based'])
        poly=np.array(PADS[40][2] if d==40 else np.add(OUTLINES[d],(180,120)),np.int32)
        cap=cv2.VideoCapture(str(ROOT.parent/row['file']))
        cap.set(cv2.CAP_PROP_POS_FRAMES,m-7)
        tiles=[]
        flags=[]
        for n in range(m-7,m+7):
            ok,raw=cap.read()
            if not ok: raise ValueError((d,n))
            img=cv2.resize(raw,(640,360),interpolation=cv2.INTER_AREA)
            gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
            if n>m-7:
                hits=pad_candidates(img,gray,prior,poly)
                gap=min((h[0] for h in hits),default=None)
                flag=gap is not None and gap<=0
                if flag: flags.append(n)
                frames.append(dict(delivery=d,frame=n,relative_to_marker=n-m,pad_flag=flag,min_gap_px=gap))
                cv2.polylines(img,[poly],True,(0,220,255),1)
                for _,x,y,r in hits:
                    cv2.circle(img,(round(x),round(y)),round(r)+1,(40,40,230),1)
                x0=int(poly[:,0].min())-55
                tile=img[165:285,x0:x0+135].copy()
                cv2.putText(tile,f'{d}/{n}',(2,13),0,.4,(255,255,255),1)
                tiles.append(tile)
            prior=gray
        cap.release()
        boards.append(np.hstack(tiles))
        summary.append(dict(delivery=d,disputed=label['reviewer_disagreement'],sequence=label['reviewer_sequence'],
                            marker_frame=m,first_flag=min(flags,default=None),
                            before_or_at_marker=any(n<=m for n in flags),at_marker=m in flags,
                            any_flag=bool(flags),verified_bat_frame=None))
    write_csv(TABLES,'bat_first_pad_frames',frames)
    write_csv(TABLES,'bat_first_pad_summary',summary)
    for offset in range(0,len(boards),5):
        cv2.imwrite(str(ROOT/f'outputs/figures/bat_first_pad_{offset//5+1}.jpg'),np.vstack(boards[offset:offset+5]))
if __name__=='__main__':
    main()
