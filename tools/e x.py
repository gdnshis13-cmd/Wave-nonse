import json, math
import numpy as np
import pdfplumber
from extract import ROOT,WORK,axes,ticks,convert

def scatter():
    p=pdfplumber.open(ROOT/'rq4_scatter.pdf').pages[0]
    out=[]
    for ax in axes(p):
        tx,ty=ticks(p,ax,'x'),ticks(p,ax,'y')
        points=[]
        colors=[]
        for obj in p.curves+p.rects:
            color=obj['non_stroking_color']
            if not isinstance(color,(tuple,list)) or len(color)!=3 or len(set(color))<2:continue
            n=len(obj['pts'])
            cx=(obj['x0']+obj['x1'])/2
            cy=(obj['y0']+obj['y1'])/2
            if n in [6,11]:cy=obj['y1']-(obj['y1']-obj['y0'])/(1+math.cos(math.pi/5))
            if not ax['x0']<cx<ax['x1'] or not ax['y0']<cy<ax['y1'] or obj['width']>20:continue
            if color not in colors:colors.append(color)
            model=colors.index(color)
            scheme= {10:0,6:1,4:2,11:5,13:4}.get(n)
            if obj['object_type']=='rect':scheme=3
            if scheme is None:raise ValueError((n,color))
            points.append([scheme,model,float(convert(tx,cx)),float(convert(ty,cy))])
        out.append(sorted(points))
    return out

def stages():
    p=pdfplumber.open(ROOT/'rq3b.pdf').pages[0]
    out=[]
    for ax in axes(p):
        tx=ticks(p,ax,'x')
        bars=[r for r in p.rects if ax['x0']-.001<=r['x0']<r['x1']<=ax['x1']+.001 and ax['y0']<r['y0']<r['y1']<ax['y1'] and r['height']<25 and r['width']>0]
        bars.sort(key=lambda r:(round(-r['y0']/2),r['x0']))
        out.append(np.array([convert(tx,r['x1'])-convert(tx,r['x0']) for r in bars]).reshape(4,4).tolist())
    return out

def heat():
    p=pdfplumber.open(ROOT/'app_heat.pdf').pages[0]
    out=[]
    for ax in axes(p):
        words=[w for w in p.extract_words() if ax['x0']<w['x0']<w['x1']<ax['x1'] and ax['y0']<p.height-w['bottom']<p.height-w['top']<ax['y1']]
        words=[w for w in words if w['text'].replace('.','',1).isdigit()]
        words.sort(key=lambda w:(round(w['top']/5),w['x0']))
        assert len(words)==16
        out.append(np.array([float(w['text']) for w in words]).reshape(4,4).tolist())
    return out

data={'scatter':scatter(),'stages':stages(),'heat':heat()}
(WORK/'extra.json').write_text(json.dumps(data,indent=2))
for k,v in data.items():
    print(k,np.round(np.array(v),4).tolist())
