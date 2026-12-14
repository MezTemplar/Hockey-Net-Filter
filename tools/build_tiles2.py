import csv, random
random.seed(11)
base = list(csv.DictReader(open('dataset/clean_tiles.csv')))
far = list(csv.DictReader(open('dataset/far_candidates.csv')))
far = random.sample(far, 2200)
out = [dict(file=r['file'], x=r['x'], y=r['y'], score=r['score']) for r in base + far]
# a_300 frame: far-side netting visible along the top; keep it identity, oversampled
for x in range(0, 1409, 128):
    out += [dict(file='samples/a_300.png', x=x, y=0, score=0)] * 6
with open('dataset/clean_tiles2.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['file', 'x', 'y', 'score']); w.writeheader(); w.writerows(out)
print(len(out))
