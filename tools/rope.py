import cv2, numpy as np
K61 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))
def rope_alpha(g, B):
    m = ((g < 75) & (B > 130)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(m.shape, np.uint8)
    for i in range(1, n):
        if st[i, 4] < 2500: continue
        ys, xs = np.nonzero(lab == i)
        (_, _), (w, h), _ = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
        a, b = max(w, h), max(min(w, h), 1)
        if a > 250 and a / b > 8 and b < 60: keep[lab == i] = 1
    keep = cv2.dilate(keep, np.ones((9, 9), np.uint8))
    return np.clip(1 - g / (B + 1e-3), 0, 1) * keep
if __name__ == '__main__':
    import sys
    for n in ['a_900', 'a_300', 'a_60', 'a_600']:
        im = cv2.imread(f'samples/{n}.png'); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        B = cv2.GaussianBlur(cv2.morphologyEx(g, cv2.MORPH_CLOSE, K61), (0, 0), 8)
        a = rope_alpha(g, B); cv2.imwrite(f'samples/rope_{n}.png', cv2.resize((a * 255).astype(np.uint8), (960, 540)))
