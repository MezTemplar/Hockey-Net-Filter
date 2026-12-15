import cv2, numpy as np, csv, sys, os
ROPE_ONLY = bool(os.environ.get('NF_ROPE_ONLY'))
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, 'tools')
from rope import rope_alpha
K9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)); K61 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))
def harvest(p):
    im = cv2.imread(p); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    B = cv2.GaussianBlur(cv2.morphologyEx(g, cv2.MORPH_CLOSE, K61), (0, 0), 8)
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, K9).astype(np.float32)
    # rope region (half-res mask -> full res)
    ar = rope_alpha(g, B)
    a_mesh = np.clip(bh / (B + 1e-3), 0, 1)
    a_mesh[bh < 10] = 0
    a = np.maximum(ar, a_mesh)
    a[B < 140] = 0                        # only trust bright, ice-like backgrounds
    ice_ok = cv2.erode((B > 150).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    Bc = np.stack([cv2.GaussianBlur(cv2.morphologyEx(im[:, :, c].astype(np.float32), cv2.MORPH_CLOSE, K61), (0, 0), 8) for c in range(3)], 2)
    F = np.clip((im.astype(np.float32) - (1 - a)[..., None] * Bc) / np.maximum(a, 0.3)[..., None], 0, 110).astype(np.uint8)
    out = []
    for y in range(0, 1080 - 383, 192):
        for x in range(0, 1920 - 383, 192):
            ap = a[y:y+384, x:x+384]; ok = ice_ok[y:y+384, x:x+384].mean()
            if ok > 0.97 and ((ap.mean() > 0.06 and (ar[y:y+384, x:x+384] > 0.5).mean() > 0.02) or (ap.mean() > 0.12 and not ROPE_ONLY)): out.append((p, x, y, float(ap.mean()), float(ok)))
    return out, (a * 255).astype(np.uint8), F
if __name__ == '__main__':
    sc = {}
    for r in csv.DictReader(open('dataset/net_scores.csv')):
        f = r['file'].replace(chr(92), '/')
        if '/raw/' in f and float(r['score']) > 0.02: sc[f] = float(r['score'])
    files = sorted(sc)
    if not ROPE_ONLY: files = [f for f in files if not (0.105 <= sc[f] <= 0.113) or hash(f) % 8 == 0]  # thin out the static idle view
    print(len(files), 'candidate frames', flush=True)
    rows = []; bank = []; fbank = []
    with ThreadPoolExecutor(6) as ex:
        for out, a, F in ex.map(harvest, files):
            for (p, x, y, m, ok) in out:
                rows.append((p, x, y, m, ok)); bank.append(a[y:y+384, x:x+384]); fbank.append(F[y:y+384, x:x+384])
    sfx = '_rope' if ROPE_ONLY else ''; np.save(f'dataset/alpha_bank{sfx}.npy', np.stack(bank)); np.save(f'dataset/fg_bank{sfx}.npy', np.stack(fbank)); print(len(bank), 'alpha patches')
    import random; random.seed(1)
    sel = random.sample(range(len(bank)), 24)
    tiles = [cv2.cvtColor(bank[i], cv2.COLOR_GRAY2BGR) for i in sel]
    cv2.imwrite('dataset/sheets/alpha_bank.jpg', np.concatenate([np.concatenate(tiles[i:i+6], 1) for i in range(0, 24, 6)], 0))
