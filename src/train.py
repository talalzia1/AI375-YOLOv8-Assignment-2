"""Run from the project root. Set PROFILE=colab for the larger experiment."""
from pathlib import Path
import os,zipfile,subprocess,random,json,hashlib,yaml,shutil
from PIL import Image
root=Path.cwd()
large=os.getenv('PROFILE')=='colab'
sizes=(1200,160,250) if large else (240,40,80)
epochs,res,batch=(12,640,16) if large else (12,448,8)
names=['person','bicycle','car','motorcycle','bus','truck']
vis={1:0,2:0,3:1,4:2,10:3,9:4,6:5}
coco={0:0,1:1,2:2,3:3,5:4,7:5}
out=root/'results'
ds=root/'sample'
def prepare():
    out.mkdir(exist_ok=True)
    seen=set()
    meta={}
    for split,n in zip(['train','val','test-dev'],sizes):
        z=root/'data'/f'{split}.zip'
        z.parent.mkdir(exist_ok=True)
        if not zipfile.is_zipfile(z):
            subprocess.run(['curl','-fL','--retry','4',f'https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-{split}.zip','-o',str(z)],check=True)
        for part in ('images','labels'):
            folder=ds/part/split
            if folder.exists(): shutil.rmtree(folder)
            folder.mkdir(parents=True)
            (folder.parent/f'{split}.cache').unlink(missing_ok=True)
        with zipfile.ZipFile(z) as arc:
            files=sorted(f for f in arc.namelist() if f.endswith('.jpg') and '/images/' in f and '__MACOSX' not in f)
            random.Random(375).shuffle(files)
            if split=="test-dev": files=files[100:]  # reserve first 100 for pilot work
            meta[split]={}
            for f in files:
                key=Path(f).stem
                b=arc.read(f)
                h=hashlib.sha256(b).hexdigest()
                if h in seen or key in seen: continue
                seen.update([h,key])
                p=ds/'images'/split/(key+'.jpg')
                p.write_bytes(b)
                with Image.open(p) as im: W,H=im.size
                labels=[]; boxes=[]; ignore=[]
                for line in arc.read(f.replace('/images/','/annotations/')[:-4]+'.txt').decode('utf-8-sig').splitlines():
                    if not line.strip(): continue
                    x,y,w,t,score,c=map(int,line.split(',')[:6])
                    r=min(W,x+w); bottom=min(H,y+t)
                    x=max(0,x); y=max(0,y)
                    if r<=x or bottom<=y: continue
                    if not score or c not in vis:
                        ignore.append([x,y,r,bottom]); continue
                    row=[vis[c],x,y,r,bottom]
                    if row in boxes: continue
                    boxes.append(row)
                    labels.append(f'{vis[c]} {(x+r)/(2*W):.8f} {(y+bottom)/(2*H):.8f} {(r-x)/W:.8f} {(bottom-y)/H:.8f}')
                (ds/'labels'/split/(key+'.txt')).write_text('\n'.join(labels))
                meta[split][key]=dict(gt=boxes,ignore=ignore,shape=[W,H],sha256=h)
                if len(meta[split])==n: break
            print(split,len(meta[split]),flush=True)
            assert len(meta[split])==n
    (out/'manifest.json').write_text(json.dumps(meta))
    (out/'dataset.yaml').write_text(yaml.safe_dump(dict(path=str(ds),train='images/train',val='images/val',test='images/test-dev',names=names)))
if __name__=='__main__':
    prepare()
    import torch,ultralytics,platform
    from ultralytics import YOLO
    gpu=torch.cuda.is_available()
    if large and not gpu: raise RuntimeError('Select a GPU runtime in Colab.')
    torch.set_num_threads(4)
    env=dict(hardware=torch.cuda.get_device_name() if gpu else platform.processor() or platform.machine(),torch=torch.__version__,ultralytics=ultralytics.__version__,python=platform.python_version(),resolution=res,sizes=sizes,epochs=epochs,batch=batch,profile='colab' if large else 'cpu')
    (out/'environment.json').write_text(json.dumps(env,indent=2))
    if not Path('yolov8n.pt').exists():
        subprocess.run(['curl','-fL','--retry','3','https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt','-o','yolov8n.pt'],check=True)
    m=YOLO('yolov8n.pt')
    m.train(data=str(out/'dataset.yaml'),epochs=epochs,batch=batch,imgsz=res,optimizer='AdamW',lr0=.001,seed=375,workers=2,device=0 if gpu else 'cpu',project=str(root/'training'),name='vis',plots=False,amp=gpu,close_mosaic=1,warmup_epochs=1,freeze=None if large else 10,warmup_bias_lr=.001)
    run=Path(m.trainer.save_dir)
    for f in ['weights/best.pt','results.csv','args.yaml']: shutil.copy2(run/f,out/Path(f).name)
