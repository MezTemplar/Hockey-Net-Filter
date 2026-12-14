import cv2, numpy as np, csv, glob, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, 'tools')
from rope import rope_alpha
K61 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61)); K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
def work(p):
    im = cv2.imread(p); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    gf = g.astype(np.float32); B = cv2.GaussianBlur(cv2.morphologyEx(gf, cv2.MORPH_CLOSE, K61), (0, 0), 8)
    ar = rope_alpha(gf, B); ys = np.nonzero((ar > 0.5).any(1))[0]
    if len(ys) < 5: return []
    ymin = ys.min()
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, K5); m = (bh > 10).astype(np.uint8)
    big = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)); thin = m & (1 - cv2.dilate(big, np.ones((7, 7), np.uint8)))
    out = []
    for y in (0, 128, 256):
        if y + 512 > ymin - 24: continue
        for x in range(0, 1409, 256): out.append((p, x, y, float(thin[y:y+512, x:x+512].mean())))
    return out
if __name__ == '__main__':
    files = sorted(glob.glob('dataset/raw/*.jpg'))
    rows = []
    with ThreadPoolExecutor(6) as ex:
        for r in ex.map(work, files): rows += r
    print(len(rows), 'tiles above a detected rope')
    with open('dataset/far_candidates.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['file', 'x', 'y', 'score']); w.writerows(rows)
    import random; random.seed(2); hi = [r for r in rows if r[3] > 0.05]; print(len(hi), 'with score>0.05')
    sel = random.sample(hi, min(32, len(hi))); T = []
    for f, x, y, s in sel:
        t = cv2.resize(cv2.imread(f)[y:y+512, x:x+512], (256, 256)); cv2.putText(t, f'{s:.3f}', (4, 18), 0, 0.55, (0, 255, 255), 2); T.append(t)
    cv2.imwrite('dataset/sheets/far_candidates.jpg', np.concatenate([np.concatenate(T[i:i+8], 1) for i in range(0, len(T) - 7, 8)], 0))
