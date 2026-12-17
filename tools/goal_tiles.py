"""Tiles that contain a hockey goal (red posts with white mesh) from frames without the near-side net.
The mesh must be left alone, so these go into the clean-tile list several times over.
Output: dataset/goal_tiles.csv (file,x,y,score) with 512x512 tiles."""
import cv2, numpy as np, csv, random, os, glob
from concurrent.futures import ThreadPoolExecutor
random.seed(5)
REPORT = [408.883, 558.717, 416.633, 95.417, 52.85, 63.35, 85.683, 96.433, 115.6, 121.2, 64.3, 68.967, 82.317, 115.35, 160.117, 117.367, 73.033, 99.5, 86.95, 144.35, 167.933, 223.25, 192.933, 212.0, 246.117, 263.4]
HOLD = {f'a_{int(t // 2) + d:05d}' for t in REPORT for d in (-1, 0, 1)}
sc = {}
for r in csv.DictReader(open('dataset/net_scores.csv')):
    f = r['file'].replace(chr(92), '/')
    if '/raw/' in f: sc[f] = float(r['score'])
def work(p):
    if os.path.basename(p)[:-4] in HOLD or sc.get(p, 1) > 0.03: return []
    im = cv2.imread(p); hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    red = (((hsv[:, :, 0] < 5) | (hsv[:, :, 0] > 172)) & (hsv[:, :, 1] > 170) & (hsv[:, :, 2] > 60) & (hsv[:, :, 2] < 200)).astype(np.uint8)
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); red[:int(0.12 * 1080)] = 0
    # goal posts are thin red lines: require a long thin red structure
    n, lab, st, cen = cv2.connectedComponentsWithStats(red, connectivity=8)
    out = []
    for i in range(1, n):
        w, h, a = st[i, 2], st[i, 3], st[i, 4]
        if max(w, h) >= 90 and a >= 300 and a <= 9 * max(w, h):   # long, thin
            cx, cy = cen[i]; x = int(np.clip(cx - 256, 0, 1920 - 512)); y = int(np.clip(cy - 256, 0, 1080 - 512))
            out.append((p, x, y, 0.0)); break
    return out
if __name__ == '__main__':
    files = sorted(f.replace(chr(92), '/') for f in glob.glob('dataset/raw/*.jpg'))
    rows = []
    with ThreadPoolExecutor(6) as ex:
        for o in ex.map(work, files): rows += o
    print(len(rows), 'goal tiles')
    with open('dataset/goal_tiles.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['file', 'x', 'y', 'score']); w.writerows(rows)
    sel = random.sample(rows, min(12, len(rows)))
    cv2.imwrite('dataset/sheets/goals.jpg', np.concatenate([np.concatenate([cv2.resize(cv2.imread(p)[y:y+512, x:x+512], (256, 256)) for p, x, y, _ in sel[i:i+6]], 1) for i in (0, 6)], 0))
