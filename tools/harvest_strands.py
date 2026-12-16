"""Real netted tiles with a repair target for the thin dark strands in them.
A strand is a long, thin, dark line (closing minus image) in a region with several of them. Its target is the image inpainted over the strand pixels. Everything else is left unsupervised.
Output: dataset/strand_img.npy (N,384,384,3 RGB), strand_tgt.npy (same), strand_mask.npy (N,384,384 0/1)."""
import cv2, numpy as np, csv, random, sys, os, glob
from concurrent.futures import ThreadPoolExecutor
K9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
def _line(angle, n=21):
    k = np.zeros((n, n), np.uint8); c = n // 2; dx, dy = np.cos(angle) * c, np.sin(angle) * c
    cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1, 1); return k
LINES = [_line(np.deg2rad(a)) for a in range(-35, 36, 10)]
REPORT = [408.883, 558.717, 416.633, 95.417, 52.85, 63.35, 85.683, 96.433, 115.6, 121.2, 64.3, 68.967, 82.317, 115.35, 160.117]
HOLD = {f'a_{int(t // 2) + d:05d}' for t in REPORT for d in (-1, 0, 1)}
def work(p):
    im = cv2.imread(p); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    clo = cv2.morphologyEx(g, cv2.MORPH_CLOSE, K9)
    cand = ((clo.astype(np.int16) - g) > 8).astype(np.uint8); cand[:int(0.25 * 1080)] = 0
    keep = np.zeros_like(cand)
    for k in LINES: keep |= cv2.morphologyEx(cand, cv2.MORPH_OPEN, k)
    dens = cv2.boxFilter(keep.astype(np.float32), -1, (61, 61))
    thick = cv2.dilate(cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), np.ones((5, 5), np.uint8))   # sticks, ropes, players: wider than a net strand
    M = cv2.dilate(keep, np.ones((3, 3), np.uint8)) * (dens > 0.07) * (1 - thick)
    sticks = []   # isolated long thin dark lines (sticks, scuffs): the model must leave these alone
    lone = ((keep > 0) & (dens <= 0.07)).astype(np.uint8)
    for y in range(0, 1080 - 383, 96):
        for x in range(0, 1920 - 383, 96):
            if lone[y:y+384, x:x+384].mean() > 0.002 and M[y:y+384, x:x+384].mean() < 0.001:
                t = im[y:y+384, x:x+384, ::-1].copy(); sticks.append((t, t.copy(), np.ones((384, 384), np.uint8)))
    if M.sum() < 3000: return [('S', sticks)]
    T = cv2.inpaint(im, M * 255, 3, cv2.INPAINT_TELEA)   # fills from the neighbours without the brightening bias of a closing
    out = [('S', sticks)]
    for y in range(0, 1080 - 383, 192):
        for x in range(0, 1920 - 383, 192):
            m = M[y:y+384, x:x+384]
            if m.mean() > 0.01: out.append(('N', (im[y:y+384, x:x+384, ::-1].copy(), T[y:y+384, x:x+384, ::-1].copy(), m.copy())))
    return out
if __name__ == '__main__':
    random.seed(9); sc = {}
    for r in csv.DictReader(open('dataset/net_scores.csv')):
        f = r['file'].replace(chr(92), '/')
        if '/raw/' in f and float(r['score']) > 0.01 and os.path.basename(f)[:-4] not in HOLD: sc[f] = float(r['score'])
    files = sorted(sc); print(len(files), 'frames', flush=True); tiles = []
    with ThreadPoolExecutor(6) as ex:
        for o in ex.map(work, files): tiles += [(k, v) for k, v in o] if o and isinstance(o[0], tuple) and o[0][0] in ('S', 'N') else o
    stick_tiles = [t for kind, v in tiles if kind == 'S' for t in v]; tiles = [v for kind, v in tiles if kind == 'N']
    random.shuffle(tiles); tiles = tiles[:3000]; random.shuffle(stick_tiles); stick_tiles = stick_tiles[:2500]; print(len(stick_tiles), 'stick/line identity tiles')
    # identity tiles from the top of the frame (ceiling trusses, glass): the model must leave these alone
    allf = sorted(f.replace(chr(92), '/') for f in glob.glob('dataset/raw/*.jpg') if os.path.basename(f)[:-4] not in HOLD); ident = []
    for f in random.sample(allf, 700):
        im = cv2.imread(f); x = random.randrange(0, 1920 - 383, 64); t = im[0:384, x:x+384, ::-1].copy(); ident.append((t, t.copy(), np.ones((384, 384), np.uint8)))
    # players and sticks from the net-free middle of the static view (the net starts below about y = 700 there)
    idle = [f for f in sorted(sc) if 0.105 <= sc[f] <= 0.113 and os.path.basename(f)[:-4] in {os.path.basename(a)[:-4] for a in allf}]
    for f in random.sample(idle, min(len(idle), 1800)):
        im = cv2.imread(f); x = random.randrange(0, 1920 - 383, 32); y = random.randrange(230, 300); t = im[y:y+384, x:x+384, ::-1].copy(); ident.append((t, t.copy(), np.ones((384, 384), np.uint8)))
    print(len(ident), 'identity tiles')
    tiles += ident + stick_tiles
    np.save('dataset/strand_img.npy', np.stack([t[0] for t in tiles])); np.save('dataset/strand_tgt.npy', np.stack([t[1] for t in tiles])); np.save('dataset/strand_mask.npy', np.stack([t[2] for t in tiles]))
    print(len(tiles), 'tiles, mean masked fraction', float(np.mean([t[2].mean() for t in tiles])))
    sel = random.sample(range(len(tiles)), 8)
    cv2.imwrite('dataset/sheets/strands.jpg', np.concatenate([np.concatenate([tiles[i][0][:, :, ::-1], tiles[i][1][:, :, ::-1], np.repeat(tiles[i][2][:, :, None] * 255, 3, 2)], 1)[::2, ::2] for i in sel[:4]], 0))
