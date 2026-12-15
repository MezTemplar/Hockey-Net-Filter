"""Real netted tiles + a 'gap' mask: pixels well away from any net line/rope response.
The net does not change those pixels, so a trained model must leave them untouched (identity loss)."""
import cv2, numpy as np, csv, random, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, 'tools')
from rope import rope_alpha
K9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)); K61 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))
HOLD_OUT = {'a_00203', 'a_00204', 'a_00205', 'a_00278', 'a_00279', 'a_00280'}   # report moments kept for validation
def work(p):
    im = cv2.imread(p); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); gf = g.astype(np.float32)
    B = cv2.GaussianBlur(cv2.morphologyEx(gf, cv2.MORPH_CLOSE, K61), (0, 0), 8)
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, K9)
    lines = ((bh > 10).astype(np.uint8) | (rope_alpha(gf, B) > 0.02).astype(np.uint8))
    near = cv2.dilate(lines, np.ones((5, 5), np.uint8))
    gap = (1 - near)
    out = []
    for y in range(0, 1080 - 383, 192):
        for x in range(0, 1920 - 383, 192):
            lf = lines[y:y+384, x:x+384].mean()
            if 0.04 < lf < 0.5 and gap[y:y+384, x:x+384].mean() > 0.12:
                out.append((im[y:y+384, x:x+384, ::-1].copy(), gap[y:y+384, x:x+384].copy(), lf))
    return out
if __name__ == '__main__':
    random.seed(4); sc = {}
    for r in csv.DictReader(open('dataset/net_scores.csv')):
        f = r['file'].replace(chr(92), '/')
        if '/raw/' in f and float(r['score']) > 0.02 and f.split('/')[-1][:-4] not in HOLD_OUT: sc[f] = float(r['score'])
    files = sorted(sc); files = [f for f in files if not (0.105 <= sc[f] <= 0.113) or random.random() < 0.125]
    print(len(files), 'frames', flush=True); tiles = []
    with ThreadPoolExecutor(6) as ex:
        for o in ex.map(work, files): tiles += o
    random.shuffle(tiles); tiles = tiles[:3500]
    np.save('dataset/gap_img.npy', np.stack([t[0] for t in tiles])); np.save('dataset/gap_mask.npy', np.stack([t[1] for t in tiles]))
    print(len(tiles), 'tiles; mean gap fraction', float(np.mean([t[1].mean() for t in tiles])))
