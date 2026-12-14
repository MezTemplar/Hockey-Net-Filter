import cv2, numpy as np, csv, glob, os
from concurrent.futures import ThreadPoolExecutor
def score(p):
    im = cv2.imread(p); g = cv2.cvtColor(cv2.resize(im,(960,540),interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    m = (bh > 14).astype(np.uint8)
    big = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((4,4),np.uint8))   # blobs (players, rope) removed -> thin lines only
    thin = m & (1 - cv2.dilate(big, np.ones((5,5),np.uint8)))
    # long straight segments: horizontal/vertical-ish runs
    h = cv2.morphologyEx(thin, cv2.MORPH_OPEN, np.ones((1,15),np.uint8)); v = cv2.morphologyEx(thin, cv2.MORPH_OPEN, np.ones((15,1),np.uint8))
    s = ((h|v)[216:].mean()) 
    return float(s)
files = sorted(glob.glob('dataset/raw/*.jpg')) + sorted(glob.glob('dataset/clips/*/00.jpg'))
refs = ['samples/b_300.png','samples/a_600.png','samples/a_900.png','samples/a_300.png','samples/a_60.png']
if __name__ == '__main__':
    for r in refs: print(r, score(r))
    with ThreadPoolExecutor(8) as ex: sc = list(ex.map(score, files))
    with open('dataset/net_scores.csv','w',newline='') as f:
        w = csv.writer(f); w.writerow(['file','score']); w.writerows(zip(files, sc))
    sc = np.array(sc); print(np.percentile(sc,[0,10,25,40,50,60,75,90,100]))
