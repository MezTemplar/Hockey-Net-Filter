import cv2, numpy as np, glob, csv
from concurrent.futures import ThreadPoolExecutor
K5=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
def tiles(p):
    im=cv2.imread(p); g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    bh=cv2.morphologyEx(g,cv2.MORPH_BLACKHAT,K5); m=(bh>10).astype(np.uint8)
    big=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((5,5),np.uint8)); thin=m&(1-cv2.dilate(big,np.ones((7,7),np.uint8)))
    out=[]
    for y in (0,256,512):
        for x in range(0,1409,256):
            out.append((p,x,y,float(thin[y:y+512,x:x+512].mean())))
    return out
if __name__=='__main__':
    files=sorted(glob.glob('dataset/raw/*.jpg'))
    with ThreadPoolExecutor(8) as ex: res=list(ex.map(tiles,files))
    rows=[r for rr in res for r in rr]
    with open('dataset/tile_scores.csv','w',newline='') as f:
        w=csv.writer(f); w.writerow(['file','x','y','score']); w.writerows(rows)
    s=np.array([r[3] for r in rows]); print(len(rows), np.percentile(s,[5,25,50,75,95]))
