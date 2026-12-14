import cv2, csv, numpy as np, random, sys
rows=[(r['file'],float(r['score'])) for r in csv.DictReader(open('dataset/net_scores.csv')) if '/raw/' in r['file'].replace(chr(92),'/')]
random.seed(1)
bins={'lo':(0,0.006),'mid1':(0.006,0.02),'mid2':(0.02,0.06),'hi':(0.06,1)}
for k,(a,b) in bins.items():
    sel=[r for r in rows if a<=r[1]<b]; print(k,len(sel))
    sel=random.sample(sel,min(20,len(sel)))
    tiles=[]
    for f,s in sel:
        im=cv2.resize(cv2.imread(f),(384,216)); cv2.putText(im,f'{s:.4f}',(5,20),0,0.6,(0,255,255),2); tiles.append(im)
    while len(tiles)%5: tiles.append(np.zeros((216,384,3),np.uint8))
    cv2.imwrite(f'dataset/sheets/{k}.jpg',np.concatenate([np.concatenate(tiles[i:i+5],1) for i in range(0,len(tiles),5)],0))
