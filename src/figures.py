from train import *
import matplotlib
matplotlib.use('Agg')
import numpy as np,matplotlib.pyplot as plt,csv,cv2
def load(name): return json.loads((out/(name+'.json')).read_text())
metrics=load('metrics')
pred=[load(t+'_detections') for t in ('Baseline','Tuned')]
meta=load('manifest')['test-dev']
colors=['#354f71','#008578']
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#31425b','font.size':10})
fig,ax=plt.subplots(figsize=(9,3.2))
for i,row in enumerate(metrics):
    vals=[row[k]*100 for k in ('precision','recall','AP50','mAP')]+[100*row['small_hits']/row['small_total'],100*row['crowded_hits']/row['crowded_total']]
    bars=ax.bar(np.arange(6)+.36*(i-.5),vals,.35,color=colors[i],label=row['model'])
    ax.bar_label(bars,fmt='%.2f',fontsize=8,padding=3)
ax.set_xticks(range(6),['Precision','Recall','AP50','AP50:95','Small recall','Crowded recall'])
ax.set_ylabel('Percent'); ax.margins(y=.25)
fig.legend(loc='upper center',ncol=2,frameon=False);fig.tight_layout(rect=[0,0,1,.9])
fig.savefig(out/'performance.png',dpi=175);plt.close()
data=np.genfromtxt(out/'results.csv',delimiter=',',names=True)
fig,axes=plt.subplots(1,3,figsize=(9,3.2))
for ax,k,title in zip(axes,['box','cls','dfl'],['Box regression','Classification','Distribution focal loss']):
    for i,t in enumerate(['train','val']):
        ax.plot(data['epoch'],data[t+k+'_loss'],color=colors[i],marker='o',ms=4,label=['Training','Validation'][i])
    ax.set_title(title,fontsize=11);ax.set_xlabel('Epoch');ax.grid(alpha=.18)
axes[0].legend(frameon=False,fontsize=8)
fig.tight_layout();fig.savefig(out/'losses.png',dpi=175);plt.close()
# Up to three scenes with detections from both models plus dense and typical examples.
keys=list(meta)
chosen=[k for k in keys if all(m[k] for m in pred)][:3]
for k in [max(keys,key=lambda k:len(meta[k]['gt'])),sorted(keys,key=lambda k:len(meta[k]['gt']))[len(keys)//2]]+keys:
    if len(chosen)==5: break
    if k not in chosen: chosen.append(k)
(out/'examples.json').write_text(json.dumps(chosen))
folder=out/'examples';folder.mkdir(exist_ok=True)
for i,k in enumerate(chosen,1):
    im=cv2.imread(str(ds/'images/test-dev'/(k+'.jpg')))
    panels=[]
    for title,boxes,color in [('Ground truth',meta[k]['gt'],(60,215,70)),('Baseline',pred[0][k],(0,184,255)),('Fine-tuned',pred[1][k],(255,215,0))]:
        pic=im.copy()
        for c,x,y,r,b,*scores in boxes:
            x,y,r,b=map(round,(x,y,r,b))
            cv2.rectangle(pic,(x,y),(r,b),color,2)
            label=names[c]+(f' {scores[0]:.2f}' if scores else '')
            pos=(x,max(15,y-4))
            cv2.putText(pic,label,pos,0,.45,(0,0,0),3,cv2.LINE_AA)
            cv2.putText(pic,label,pos,0,.45,color,1,cv2.LINE_AA)
        cv2.imwrite(str(folder/f'{i}_{title.replace(" ","_")}.jpg'),pic)
        panel=cv2.resize(pic,(600,round(600*pic.shape[0]/pic.shape[1])))
        panel=cv2.copyMakeBorder(panel,46,0,0,4,cv2.BORDER_CONSTANT,value=(44,36,20))
        cv2.putText(panel,f'{title}   /   {len(boxes)}',(15,32),0,.86,(255,255,255),2)
        panels.append(panel)
    cv2.imwrite(str(folder/f'comparison_{i}.jpg'),np.hstack(panels))
