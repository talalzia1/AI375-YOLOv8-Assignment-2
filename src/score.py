"""Class-aligned AP and fixed operating point. Test data are never used for fitting."""
import torchvision
from train import *
import numpy as np, time, csv,torch,cv2
from ultralytics import YOLO
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
torch.set_num_threads(4)
cv2.setNumThreads(1)
meta=json.loads((out/'manifest.json').read_text())['test-dev']
res=json.loads((out/'environment.json').read_text())['resolution']
def xywh(x,y,r,b): return [x,y,r-x,b-y]
def overlap(a,B,ioa=False):
    if not len(B): return np.zeros(0)
    A=np.array(a); B=np.array(B)
    inter=np.prod(np.maximum(0,np.minimum(A[2:],B[:,2:])-np.maximum(A[:2],B[:,:2])),1)
    area=np.prod(A[2:]-A[:2])
    return inter/np.maximum(1e-9,area if ioa else area+np.prod(B[:,2:]-B[:,:2],1)-inter)
gt=COCO()
ann=[]
for i,d in enumerate(meta.values()):
    for c,x,y,r,b in d['gt']:
        ann.append(dict(id=len(ann)+1,image_id=i,category_id=c,bbox=xywh(x,y,r,b),area=(r-x)*(b-y),iscrowd=0))
gt.dataset=dict(images=[dict(id=i) for i in range(len(meta))],categories=[dict(id=i,name=n) for i,n in enumerate(names)],annotations=ann,info={})
gt.createIndex()
def evaluate(tag,weights,mapper):
    model=YOLO(weights)
    predictions={}; detections=[]; times=[]; confidence=[]
    n=tp=small=stp=dense=dtp=fp=0
    opts=dict(imgsz=res,rect=False,conf=.001,iou=.7,max_det=300,classes=list(mapper),verbose=False,device=0 if torch.cuda.is_available() else 'cpu')
    for i,(key,d) in enumerate(meta.items()):
        im=cv2.imread(str(ds/'images/test-dev'/(key+'.jpg')))
        if i==0:
            for _ in range(5): model.predict(im,**opts)
        start=time.perf_counter()
        result=model.predict(im,**opts)[0]
        rows=result.boxes.data.cpu().numpy().tolist()
        times.append((time.perf_counter()-start)*1000)
        boxes=d['gt']; n+=len(boxes)
        tiny={j for j,(_,x,y,r,b) in enumerate(boxes) if (r-x)*(b-y)<1024}
        small+=len(tiny)
        crowded=len(boxes)>=50
        if crowded: dense+=len(boxes)
        hit=set(); preds=[]
        for x,y,r,b,s,c in sorted(rows,key=lambda a:-a[4]):
            cat=mapper[int(c)]
            box=[x,y,r,b]
            if r<=x or b<=y: continue
            if max(overlap(box,d['ignore'],True),default=0)>.5 and max(overlap(box,[g[1:] for g in boxes]),default=0)<.5: continue
            detections.append(dict(image_id=i,category_id=cat,bbox=xywh(*box),score=s))
            if s<.10: continue
            confidence.append(s)
            candidates=[j for j,g in enumerate(boxes) if j not in hit and g[0]==cat]
            scores=overlap(box,[boxes[j][1:] for j in candidates])
            ok=bool(len(scores) and max(scores)>=.5)
            if ok:
                j=candidates[int(scores.argmax())]; hit.add(j)
                tp+=1; stp+=int(j in tiny); dtp+=int(crowded)
            else: fp+=1
            preds.append([cat,*box,s,ok])
        predictions[key]=preds
    (out/f'{tag}_detections.json').write_text(json.dumps(predictions))
    (out/f'{tag}_coco.json').write_text(json.dumps(detections))
    ap=ap50=0.
    if detections:
        ev=COCOeval(gt,gt.loadRes(detections),'bbox')
        ev.evaluate(); ev.accumulate(); ev.summarize()
        ap,ap50=ev.stats[:2]
    ms=float(np.mean(times))
    row=dict(model=tag,precision=tp/max(tp+fp,1),recall=tp/n,AP50=ap50,mAP=ap,ms=ms,FPS=1000/ms,TP=tp,FP=fp,FN=n-tp,small_hits=stp,small_total=small,crowded_hits=dtp,crowded_total=dense,mean_conf=float(np.mean(confidence)) if confidence else None)
    print(row,flush=True)
    return row
rows=[evaluate('Baseline','yolov8n.pt',coco),evaluate('Tuned',out/'best.pt',{i:i for i in range(6)})]
with open(out/'comparison.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
(out/'metrics.json').write_text(json.dumps(rows,indent=2))
