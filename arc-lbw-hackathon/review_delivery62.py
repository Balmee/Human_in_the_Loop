import csv,sqlite3
from pathlib import Path
import cv2,numpy as np,matplotlib.pyplot as plt
from native_review import frame_elapsed_s
root=Path(__file__).resolve().parent
out=root/'outputs/figures/native_review'
def rows(name):
    with (root/'outputs/tables'/name).open() as f:
        return [r for r in csv.DictReader(f) if r['delivery']=='62']
q=rows('delivery_quality.csv')[0]
with sqlite3.connect((root.parent/'lbw.sqlite').as_uri()+'?mode=ro',uri=True) as db:
    trace=np.array(db.execute('select t_ms-?,ax,ay,az from samples where delivery=62 and tag=? and abs(t_ms-?)<110 order by t_ms',(float(q['contact_t_ms']),q['contact_tag'],float(q['contact_t_ms']))).fetchall())
fig,axes=plt.subplots(3,9,figsize=(19,8),gridspec_kw={'height_ratios':[1,1,.9]})
for row,(camera,x,y) in enumerate([('iphone15',775,620),('iphone17',590,560)]):
    meta=next(r for r in rows('video_audit.csv') if r['camera']==camera)
    path=root.parent/meta['file']
    pts=frame_elapsed_s(path)
    cap=cv2.VideoCapture(str(path))
    for ax,i in zip(axes[row],range(193,202)):
        cap.set(cv2.CAP_PROP_POS_FRAMES,i)
        ok,frame=cap.read()
        assert ok
        ax.imshow(frame[y:y+350,x:x+350,::-1])
        ax.set_title(f'{camera}  #{i}\n{1000*(pts[i]-float(meta["contact_video_s"])):+.1f} ms',fontsize=10)
        ax.axis('off')
    cap.release()
gs=axes[-1,0].get_subplotspec().get_gridspec()
for ax in axes[-1]: ax.remove()
ax=fig.add_subplot(gs[2,:])
ax.plot(trace[:,0],np.linalg.norm(trace[:,1:],axis=1),'.-',label='Acceleration magnitude (recorded units)')
ax.axvline(0,color='gray',label='Arc contact marker')
ax.axvline(14.052,color='red',ls=':',label='Detected peak +14.1 ms')
ax.set_xlabel('Milliseconds from Arc marker. Camera placement uses metadata; cross-camera and sensor sync unverified.')
ax.legend()
fig.tight_layout()
fig.savefig(out/'d62_frames_trace.jpg',dpi=130)

