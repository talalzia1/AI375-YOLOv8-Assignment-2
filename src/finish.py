"""Insert a supplied GitHub URL and package this experiment with no retraining."""
from pathlib import Path
import subprocess,sys,zipfile,cv2,json
repo=input('Paste your GitHub repository URL: ').strip() if len(sys.argv)==1 else sys.argv[1]
if not repo: raise ValueError('The assignment requires a repository URL.')
subprocess.run([sys.executable,'src/report.py',repo],check=True)
clip=cv2.VideoCapture('results/demo.mp4')
length=clip.get(cv2.CAP_PROP_FRAME_COUNT)/max(.001,clip.get(cv2.CAP_PROP_FPS))
clip.release()
assert 15<=length<=20,'Missing or invalid demo. Run python src/demo.py'
for path in ['best.pt','comparison.csv','results.csv','args.yaml','metrics.json','Report.pdf','Report.docx','losses.png','performance.png']:
    assert (Path('results')/path).stat().st_size
assert len(list(Path('results/examples').glob('comparison_*.jpg')))==5
with zipfile.ZipFile('VisDrone_AI375_Assignment_02.zip','w',zipfile.ZIP_DEFLATED) as z:
    for folder in ['src','results']:
        for f in Path(folder).rglob('*'):
            if f.is_file() and '__pycache__' not in f.parts:z.write(f)
    for f in ['README.txt','requirements.txt','AI375.ipynb']:
        if Path(f).exists():z.write(f)
print('Created VisDrone_AI375_Assignment_02.zip. Check that your GitHub repository contains the source and outputs.')
