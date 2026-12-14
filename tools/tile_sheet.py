import cv2, csv, numpy as np, random
rows=[(r['file'],int(r['x']),int(r['y']),float(r['score'])) for r in csv.DictReader(open('dataset/tile_scores.csv'))]
rows.sort(key=lambda r:r[3]); n=len(rows); random.seed(0)
out=[]
for q in (0.02,0.15,0.3,0.45,0.6,0.8):
    c=int(q*n); sel=random.sample(rows[c:c+n//50],8); line=[]
    for f,x,y,s in sel:
        t=cv2.resize(cv2.imread(f)[y:y+512,x:x+512],(256,256)); cv2.putText(t,f'{s:.3f}',(4,18),0,0.55,(0,255,255),2); line.append(t)
    out.append(np.concatenate(line,1))
cv2.imwrite('dataset/sheets/tiles.jpg',np.concatenate(out,0))
