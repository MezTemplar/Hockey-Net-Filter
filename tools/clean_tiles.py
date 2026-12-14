import cv2, numpy as np, glob, csv
from concurrent.futures import ThreadPoolExecutor
K=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(31,31))
def rope_mask(p):
    g=cv2.cvtColor(cv2.imread(p),cv2.COLOR_BGR2GRAY)
    s=cv2.resize(g,(960,540),interpolation=cv2.INTER_AREA)
    bh=cv2.morphologyEx(s,cv2.MORPH_BLACKHAT,K); m=(bh>45).astype(np.uint8)
    n,lab,st,_=cv2.connectedComponentsWithStats(m,connectivity=8)
    out=np.zeros_like(m)
    for i in range(1,n):
        if st[i,4]<150: continue
        ys,xs=np.nonzero(lab==i); (_,_),(w,h),_=cv2.minAreaRect(np.stack([xs,ys],1).astype(np.float32))
        a,b=max(w,h),min(w,h)
        if a>80 and b<25 and a/max(b,1)>5: out[lab==i]=1
    return cv2.dilate(out,np.ones((41,41),np.uint8))
def work(p):
    rm=rope_mask(p); return p,rm
if __name__=='__main__':
    sc={}
    for r in csv.DictReader(open('dataset/tile_scores.csv')): sc.setdefault(r['file'],[]).append((int(r['x']),int(r['y']),float(r['score'])))
    files=sorted(sc)
    keep=[]
    with ThreadPoolExecutor(8) as ex:
        for p,rm in ex.map(work,files):
            for x,y,s in sc[p]:
                if s<0.035 and rm[y//2:(y+512)//2, x//2:(x+512)//2].sum()==0: keep.append((p,x,y,s))
    with open('dataset/clean_tiles.csv','w',newline='') as f:
        w=csv.writer(f); w.writerow(['file','x','y','score']); w.writerows(keep)
    print(len(keep))
