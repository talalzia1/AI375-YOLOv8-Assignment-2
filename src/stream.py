"""Record 18 seconds of live HLS inference, with a standard segment buffer."""
from train import out
import cv2,torch,time,json,requests,tempfile,concurrent.futures,urllib.parse,subprocess
from ultralytics import YOLO
from pathlib import Path
torch.set_num_threads(4)
cv2.setNumThreads(1)
size=json.loads((out/'environment.json').read_text())['resolution']
model=YOLO(out/'best.pt')
url='https://stream.cam.neopos.pl/cam5/stream.m3u8'
def get(u):
    r=requests.get(u,timeout=30); r.raise_for_status(); return r
manifest=get(url).text
items=[s for s in manifest.splitlines() if s.endswith('.ts')][-4:]
assert len(items)==4
def buffer_segment(item):
    path=Path(tmp)/Path(item).name
    path.write_bytes(get(urllib.parse.urljoin(url,item)).content)
    return str(path)
with tempfile.TemporaryDirectory() as tmp, concurrent.futures.ThreadPoolExecutor(4) as pool:
    queue=[pool.submit(buffer_segment,s) for s in items]
    count=hits=0; start=None; writer=None
    for task in queue:
        cap=cv2.VideoCapture(task.result())
        rate=cap.get(cv2.CAP_PROP_FPS)
        if rate<=0: raise IOError('HLS decode failed')
        if writer is None:
            writer=cv2.VideoWriter(tmp+'/live.mp4',cv2.VideoWriter_fourcc(*'mp4v'),rate,(1280,720))
        while count<round(18*rate):
            ok,im=cap.read()
            if not ok: break
            im=cv2.resize(im,(1280,720))
            if not count:
                model.predict(im,imgsz=size,verbose=False)
                start=time.perf_counter()
            time.sleep(max(0,start+count/rate-time.perf_counter()))
            t=time.perf_counter()
            r=model.predict(im,imgsz=size,conf=.30,rect=False,verbose=False)[0]
            fps=1/(time.perf_counter()-t)
            frame=r.plot(line_width=2,font_size=14)
            cv2.rectangle(frame,(0,663),(1280,720),(43,32,18),-1)
            cv2.putText(frame,f'YOLOv8n  |  Sport Arena Myslenice   /   HLS     {count/rate:04.1f} s      {len(r.boxes)} detections     {fps:.1f} inference FPS',(20,701),0,.68,(242,249,255),2,cv2.LINE_AA)
            writer.write(frame);count+=1;hits+=int(len(r.boxes)>0)
        cap.release()
        if count>=round(18*rate): break
    elapsed=time.perf_counter()-start
    writer.release()
    print(count,hits,elapsed)
    assert count==round(18*rate) and hits and elapsed<20
    subprocess.run(['ffmpeg','-v','error','-y','-i',tmp+'/live.mp4','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'demo.mp4')],check=True)
    (out/'stream.json').write_text(json.dumps(dict(source=url,playlist=manifest,segments=items,frames=count,positive_frames=hits,elapsed=elapsed,rate=rate),indent=2))
