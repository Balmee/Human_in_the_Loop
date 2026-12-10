from pathlib import Path
import cv2,numpy as np,csv
from PIL import Image,ImageDraw
root=Path(__file__).resolve().parent
board=Image.new('RGB',(1750,1050),'white')
for j,cam in enumerate(('iphone15','iphone17')):
    cap=cv2.VideoCapture(str(next((root.parent/'lbw-videos').glob('6b19479e70d8aa6ffa278c94_'+cam+'.mp4'))))
    for k,i in enumerate(range(186,200)):
        cap.set(cv2.CAP_PROP_POS_FRAMES,i)
        ok,f=cap.read()
        x,y=(750,680) if j==0 else (70 if i<195 else 430,660)
        crop=f[y:y+400,x:x+800]
        img=Image.fromarray(crop[:,:,::-1]).resize((250,190))
        px,py=k%7*250,(2*j+k//7)*250
        board.paste(img,(px,py))
        ImageDraw.Draw(board).text((px,py+191),f'{cam} {i}',fill='black')
    cap.release()
board.save(root/'outputs/figures/native_review/d62_bounce_track.jpg')

