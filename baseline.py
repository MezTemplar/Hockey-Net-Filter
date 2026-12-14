import cv2, numpy as np, sys
def net_mask(img, k=7, thr=18):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
    m = (bh > thr).astype(np.uint8)*255
    return cv2.dilate(m, np.ones((3,3),np.uint8))
def run(src, dst, maskdst):
    img = cv2.imread(src)
    m = net_mask(img)
    out = cv2.inpaint(img, m, 3, cv2.INPAINT_TELEA)
    cv2.imwrite(dst, out); cv2.imwrite(maskdst, m)
run('a_900.png','out_a900.png','mask_a900.png')
run('a_300.png','out_a300.png','mask_a300.png')
run('a_60.png','out_a60.png','mask_a60.png')
a=cv2.imread('out_a900.png');cv2.imwrite('ocrop_a900.png',a[680:1080,700:1300])
a=cv2.imread('out_a300.png');cv2.imwrite('ocrop_a300.png',a[760:1080,1100:1700])
