"""Live capture only. Frames are streamed to disk, then encoded at the measured frame rate."""
from pathlib import Path
import cv2,time,tempfile,json,sys,torch
from ultralytics import YOLO
def record():
    folder=Path('results')
    model=YOLO(folder/'best.pt')
    size=json.loads((folder/'environment.json').read_text())['resolution']
    torch.set_num_threads(4)
    cam=cv2.VideoCapture(int(sys.argv[1]) if len(sys.argv)>1 else 0)
    if not cam.isOpened(): raise RuntimeError('Allow camera access, close other camera apps or try python src/demo.py 1')
    cam.set(cv2.CAP_PROP_FRAME_WIDTH,960); cam.set(cv2.CAP_PROP_FRAME_HEIGHT,540)
    print('Aim at a permitted view of vehicles or pedestrians. Press SPACE in the preview to record. Esc cancels.')
    start=None; count=0; hits=0
    with tempfile.TemporaryDirectory() as tmp:
        try:
            while True:
                ok,frame=cam.read()
                if not ok: raise RuntimeError('Camera disconnected')
                ts=time.perf_counter()
                r=model.predict(frame,imgsz=size,rect=False,conf=.10,verbose=False)[0]
                image=r.plot(line_width=2)
                fps=1/max(time.perf_counter()-ts,.001)
                elapsed=time.perf_counter()-start if start else 0
                label=f'REC {elapsed:.1f} s' if start else 'SPACE to record'
                cv2.rectangle(image,(0,0),(420,36),(28,36,45),-1)
                cv2.putText(image,f'{label}   |   {fps:.1f} inference FPS',(8,25),0,.62,(255,255,255),2)
                cv2.imshow('VisDrone - YOLOv8n',image)
                k=cv2.waitKey(1)&255
                if k==27: raise SystemExit('Cancelled')
                if start:
                    if not cv2.imwrite(f'{tmp}/{count}.jpg',image): raise IOError('Check free disk space')
                    count+=1; hits+=int(len(r.boxes)>0)
                    if elapsed>=18: break
                elif k==32: start=time.perf_counter()
        finally:
            cam.release(); cv2.destroyAllWindows()
        if hits==0 or count<2: raise RuntimeError('No useful detections. Try a different view.')
        dst=folder/'demo.mp4'
        writer=cv2.VideoWriter(str(dst),cv2.VideoWriter_fourcc(*'mp4v'),count/18,(image.shape[1],image.shape[0]))
        if not writer.isOpened(): raise RuntimeError('MP4 encoder unavailable')
        for i in range(count): writer.write(cv2.imread(f'{tmp}/{i}.jpg'))
        writer.release()
        print(dst,count,'frames,',hits,'with detections. Review the clip before submission.')
if __name__=='__main__': record()
