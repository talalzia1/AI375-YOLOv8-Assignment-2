from train import *
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from docx import Document
from docx.shared import Pt,Inches,RGBColor
import csv,sys,re
def read(name):return json.loads((out/(name+'.json')).read_text())
a,b=read('metrics');env=read('environment');keys=read('examples')
meta=read('manifest')['test-dev']
pred=[read(t+'_detections') for t in ('Baseline','Tuned')]
rows=list(csv.DictReader(open(out/'results.csv')))
repo=sys.argv[1].strip().rstrip('/') if len(sys.argv)>1 else ''
if repo and not re.fullmatch(r'https://github.com/[\w.-]+/[\w.-]+',repo):raise ValueError('Use https://github.com/owner/repository')
pdf=Canvas(str(out/'Report.pdf'),pagesize=(595,842));pdf.setTitle('Small object detection with YOLOv8n')
doc=Document();sec=doc.sections[0]
sec.page_height=Pt(842);sec.page_width=Pt(595);sec.left_margin=sec.right_margin=Pt(44);sec.top_margin=sec.bottom_margin=Pt(42)
style=doc.styles['Normal'];style.font.name='Calibri';style.font.size=Pt(10.5);style.paragraph_format.space_after=Pt(6);style.paragraph_format.line_spacing=1.06
navy='#142D48';teal='#00786D';gray='#44596E'
def line(x,y,t,s=11,col=navy,bold=False):
    pdf.setFillColor(HexColor(col));pdf.setFont('Helvetica-Bold' if bold else 'Helvetica',s);pdf.drawString(x,y,t)
def page(num,title):
    global y
    if num>1:
        assert y>36,y
        pdf.showPage();doc.add_page_break()
    line(44,797,'AI 375    /    COMPUTER VISION                                      ASSIGNMENT 02     /     VISDRONE',10,teal,True)
    line(44,753,title,23,navy,True)
    pdf.setStrokeColor(HexColor('#BAD2D4'));pdf.line(44,53,551,53)
    line(44,34,'AI 375    /    VISDRONE',9,gray,True);line(505,34,f'0{num} / 05',9,teal,True)
    y=724
    p=doc.add_paragraph();r=p.add_run('AI 375     /     COMPUTER VISION      +      ASSIGNMENT 02                                    0'+str(num)+' / 05');r.bold=True;r.font.color.rgb=RGBColor.from_string('00786D')
    p=doc.add_paragraph();r=p.add_run(title);r.bold=True;r.font.size=Pt(21)
def para(t,head=False):
    global y
    s=13 if head else 11
    if head:y-=6
    for l in simpleSplit(t,'Helvetica-Bold' if head else 'Helvetica',s,505):
        line(44,y,l,s,teal if head else navy,head);y-=16
    y-=7
    r=doc.add_paragraph().add_run(t)
    if head:r.bold=True;r.font.size=Pt(13);r.font.color.rgb=RGBColor.from_string('00786D')
def pic(path,maxh):
    global y
    p=out/path
    w,h=Image.open(p).size;f=min(506/w,maxh/h)
    pdf.drawImage(str(p),(595-w*f)/2,y-h*f+5,w*f,h*f);y-=h*f+12
    doc.add_picture(str(p),width=Pt(w*f*.95))
def pct(v):return f'{100*v:.2f}%'
def ratio(m,k):return m[k+'_hits']/max(1,m[k+'_total'])
def change(x,z):return f'{100*(z-x):+.2f} percentage points'
def conf(x):return f'{x:.3f}' if x!=None else 'none'
def table(data):
    global y
    t=doc.add_table(rows=0,cols=3);t.style='Light Shading Accent 1'
    for i,row in enumerate(data):
        pdf.setFillColor(HexColor(navy if i==0 else '#EDF4F5' if i%2 else '#F8FAFC'));pdf.rect(44,y-7,507,21,fill=1,stroke=0)
        cells=t.add_row().cells
        for cell,x,txt in zip(cells,[53,290,430],row):
            line(x,y,str(txt),10,'#FFFFFF' if i==0 else navy,i==0);cell.text=str(txt)
        y-=21
    y-=10
tr,v,te=env['sizes'];sz=env['resolution']
page(1,'Small object detection with YOLOv8n')
para('YOLOv8n     |     AI 375 Computer Vision')
para('Research question',True)
para(f'Does adapting a COCO detector to aerial views help it find small objects? On {te} VisDrone test-dev images, fine-tuning changed mean AP across IoU thresholds from {pct(a["mAP"])} to {pct(b["mAP"])}. At a fixed confidence of 0.10, the model found {b["small_hits"]} of {b["small_total"]} small targets, compared with {a["small_hits"]} for the original detector.')
para('Data and sampling',True)
para(f'The experiment uses {tr} training images, {v} validation images and {te} labelled test-dev images from VisDrone2019-DET. Each official split was sorted and shuffled with seed 375. The first 100 shuffled test images were reserved for exploratory work. The final test sample excludes the pilot images. Image identifiers and file hashes were checked across splits.')
para('How labels were aligned',True)
para('The category numbers in COCO and VisDrone have different meanings. I merged pedestrian and people into person, mapped motor to motorcycle, and kept bicycle, car, bus and truck. Both detectors were scored on these six groups. This narrower task does not measure performance on vans or either tricycle class.')
para('Each annotation was clipped to its image. Empty boxes and duplicate targets were removed. The training labels use normalized centre coordinates, width and height. Ignored regions and excluded categories supply no positive training label. At evaluation, a detection mostly inside an ignored region was omitted unless it overlapped a valid target at IoU 0.50 or above.')
para('Real-time demonstration',True)
para('The accompanying recording runs the tuned detector on a buffered live parking camera at Sport Arena Myslenice in Poland. A 0.30 display threshold reduces overlapping labels. The 18-second clip shows predicted classes, confidence scores and instantaneous inference FPS. This separate view demonstrates inference and contributes no test scores.' if (out/'stream.json').exists() else 'The recording script overlays class labels, confidence and inference speed on the camera stream. The demonstration contributes no test scores.')
para('Source code',True)
para(repo or 'GitHub publication pending. The accompanying src folder contains the executable scripts.')
if repo: pdf.linkURL(repo,(44,y+18,550,y+38))
page(2,'Training and validation')
para('Controlled comparison',True)
para(f'Both models start from the same pretrained yolov8n.pt weights. The baseline remains unchanged. The second model learned from the training split using AdamW, an initial learning rate of 0.001, batch size {env["batch"]} and {env["epochs"]} epochs. Both use square {sz} x {sz} inputs. '+('The first ten model modules were frozen to limit CPU cost.' if env['profile']=='cpu' else 'The GPU run updates the backbone as well as the detection head.'))
para(f'The training run used Python {env["python"]}, Ultralytics {env["ultralytics"]} and PyTorch {env["torch"]} on {env["hardware"]}. Ultralytics selected best.pt using validation fitness. Test images played no role in gradient updates or checkpoint selection.')
pic('losses.png',183)
para('What changed during training?',True)
para(f'Validation classification loss moved from {float(rows[0]["val/cls_loss"]):.3f} to {float(rows[-1]["val/cls_loss"]):.3f}. Box loss moved from {float(rows[0]["val/box_loss"]):.3f} to {float(rows[-1]["val/box_loss"]):.3f}. The highest validation mAP50-95 was {pct(max(float(r["metrics/mAP50-95(B)"]) for r in rows))}. The held-out scores on the next page test whether this learning transferred to unseen scenes.')
para('Scoring protocol',True)
para('AP uses COCO evaluation with detections from confidence 0.001, class-wise NMS at IoU 0.70 and a maximum of 300 predictions per image before COCO limits. Precision and recall use confidence 0.10 and greedy one-to-one class matches at IoU 0.50. An object counts as small below 1,024 original pixels of area. Crowded images contain at least 50 retained objects.')
page(3,'Results on the held-out images')
table([['Measure','Baseline','Fine-tuned']]+[[label,*[fmt(m[k]) for m in (a,b)]] for label,k,fmt in [('Precision','precision',pct),('Recall','recall',pct),('mAP at IoU 0.50','AP50',pct),('mAP at IoU 0.50 to 0.95','mAP',pct),('Time per image (ms)','ms',lambda x:f'{x:.2f}'),('Frames per second','FPS',lambda x:f'{x:.2f}'),('Mean confidence','mean_conf',conf),('True positives','TP',str),('False positives','FP',str),('Missed targets','FN',str)]])
pic('performance.png',172)
para('Detection quality and throughput',True)
para(f'Precision changed by {change(a["precision"],b["precision"])} and recall by {change(a["recall"],b["recall"])}. The tuned detector produced {b["FP"]} false positives versus {a["FP"]} for the baseline. Mean confidence includes only retained predictions, so a higher mean can also result from dropping weak detections.')
para('Time covers one decoded image at a time, including preprocessing, prediction, suppression and transfer of boxes to CPU. Five warm-up calls preceded each timed run. FPS is 1,000 divided by mean milliseconds. These single-run figures depend on processor load and postprocessing cost.')
page(4,'Five matched test scenes')
for i,k in enumerate(keys,1):
    pic(f'examples/comparison_{i}.jpg',93)
    para(f'{i:02d}   {k}     |     Matched targets    {sum(p[-1] for p in pred[0][k])} baseline    /    {sum(p[-1] for p in pred[1][k])} tuned')
page(5,'What the detector still misses')
para('Small targets and crowding',True)
para(f'Small-object recall changed from {pct(ratio(a,"small"))} to {pct(ratio(b,"small"))}. The tuned model missed {b["small_total"]-b["small_hits"]} small targets. Resizing a wide aerial frame to {sz} pixels leaves few features for a distant pedestrian. A small box displacement can also push a correct class prediction below the IoU threshold.')
para(f'Across {sum(len(d["gt"])>=50 for d in meta.values())} crowded images, recall changed from {pct(ratio(a,"crowded"))} to {pct(ratio(b,"crowded"))} across {a["crowded_total"]} targets. Overlap and occlusion are plausible explanations for missed objects. This grouping cannot isolate their effect from object size or class frequency.')
para('Reading the visual comparison',True)
para('The panels show ground truth, original predictions and tuned predictions from left to right. The first examples favor scenes where both models returned boxes. Dense and typical scenes supply additional context. The aggregate scores include every test image. Full-resolution panels in examples show individual class labels and confidence values.')
k=keys[3]
para(f'In scene 04, the baseline matched {sum(p[-1] for p in pred[0][k])} of {len(meta[k]["gt"])} targets and the tuned model matched {sum(p[-1] for p in pred[1][k])}. In this scene, counting the predicted boxes alone would overstate the number of correct detections.')
para('Conclusion and limitations',True)
para(f'At the chosen threshold, fine-tuning {"improved" if b["small_hits"]>a["small_hits"] else "did not improve"} small-object recall. The change in mAP50-95 was {change(a["mAP"],b["mAP"])}. AP summarizes a range of confidence thresholds, while recall here describes one setting. The two measures can move in different directions.')
para('One run on a subset cannot establish how stable the result is across seeds or locations. A useful follow-up would compare a higher input resolution at equal settings for both detectors and measure the extra time per frame. Validation data should guide the choice of a deployment threshold.')
para('References',True)
para('VisDrone2019-DET   github.com/VisDrone/VisDrone-Dataset\nUltralytics YOLOv8   docs.ultralytics.com/models/yolov8/\nCOCO evaluation   github.com/cocodataset/cocoapi')
assert y>36,y
pdf.save();doc.save(out/'Report.docx')
