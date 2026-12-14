import subprocess, random, sys, os
from pathlib import Path
FF = r"C:\Program Files\ffmpeg\bin\ffmpeg.exe"
V = {'a': r"C:\Users\shaun\Videos\CVCA Hockey\stream-20261212-183449-1.avi",
     'b': r"C:\Users\shaun\Videos\CVCA Hockey\stream-20261212-185449-1.avi"}
root = Path('dataset'); (root/'raw').mkdir(parents=True, exist_ok=True); (root/'clips').mkdir(exist_ok=True)
tag = sys.argv[1]
if len(sys.argv) > 2 and sys.argv[2] == 'clips':
    rnd = random.Random(7 if tag == 'a' else 8)
    for s in sorted(rnd.sample(range(5, 1190), 40)):
        d = root/'clips'/f'{tag}_{s:05d}'; d.mkdir(exist_ok=True)
        subprocess.run([FF, '-hide_banner', '-loglevel', 'error', '-y', '-ss', str(s), '-i', V[tag], '-frames:v', '9',
                        '-q:v', '2', str(d/'%02d.jpg')], check=True)
else:
    subprocess.run([FF, '-hide_banner', '-loglevel', 'error', '-y', '-i', V[tag], '-vf', 'fps=1/2', '-q:v', '2',
                    '-start_number', '0', str(root/'raw'/f'{tag}_%05d.jpg')], check=True)
