from pathlib import Path
import json, re, os
import numpy as np
import pdfplumber
from pypdf import PdfReader
from pypdf.generic import ContentStream

ROOT=Path(os.environ.get('WAVE_SOURCE','/Users/yuyu/Downloads/WAVE_TIFS_Overleaf'))/'figures'
WORK=Path(os.environ.get('WAVE_WORK','/Users/yuyu/Downloads/.wave-numeric-work'))

def white(c): return c in (1, 1.0, (1,1,1)) or c == [1,1,1]
def axes(page):
    out=[r for r in page.rects if white(r['non_stroking_color']) and r['width']>65 and r['height']>50 and r['width']<page.width*.95]
    return sorted(out, key=lambda a:(round(-a['y0']/15),a['x0']))

def ticks(page,a,which):
    words=[w for w in page.extract_words() if re.fullmatch(r'-?\d+(?:\.\d+)?',w['text'])]
    pts=[]
    if which=='y':
        marks=[l for l in page.lines if l['height']<1e-5 and 1<l['width']<6 and min(abs(l['x1']-a['x0']),abs(l['x0']-a['x0']))<.01 and a['y0']-.1<=l['y0']<=a['y1']+.1]
        if marks:marks=[l for l in marks if l['width']>max(m['width'] for m in marks)-.01]
        for l in marks:
            cand=[w for w in words if 0<a['x0']-w['x1']<23 and abs(page.height-(w['top']+w['bottom'])/2-l['y0'])<7]
            if cand:
                w=min(cand,key=lambda w:abs(page.height-(w['top']+w['bottom'])/2-l['y0']))
                pts.append([l['y0'],float(w['text'])])
    else:
        marks=[l for l in page.lines if l['width']<1e-5 and 2.5<l['height']<6 and min(abs(l['y1']-a['y0']),abs(l['y0']-a['y0']))<.01 and a['x0']-.1<=l['x0']<=a['x1']+.1]
        for l in marks:
            cand=[w for w in words if 0<w['top']-(page.height-a['y0'])<20 and abs((w['x0']+w['x1'])/2-l['x0'])<4]
            if cand:
                w=min(cand,key=lambda w:abs((w['x0']+w['x1'])/2-l['x0']))
                pts.append([l['x0'],float(w['text'])])
    pts=np.unique(np.array(pts),axis=0) if pts else np.empty((0,2))
    if len(pts)<2: return {'ticks':pts.tolist(),'fit':None}
    cf=np.polyfit(pts[:,0],pts[:,1],1)
    err=float(np.max(abs(np.polyval(cf,pts[:,0])-pts[:,1])))
    mode='linear'
    if err>.05 and np.all(pts[:,1]>0):
        lf=np.polyfit(pts[:,0],np.log10(pts[:,1]),1)
        le=float(np.max(abs(np.polyval(lf,pts[:,0])-np.log10(pts[:,1]))))
        if le<.0001: cf=lf;mode='log10';err=le
    return {'ticks':pts.tolist(),'fit':cf.tolist(),'mode':mode,'fit_error':err}

def convert(t,p):
    z=np.polyval(t['fit'],p)
    return 10**z if t['mode']=='log10' else z

def marker_calls(path):
    reader=PdfReader(path)
    ops=ContentStream(reader.pages[0].get_contents(), reader).operations
    mat=np.eye(3); stack=[];rgb=None;out=[]
    for args,op in ops:
        if op==b'q': stack.append((mat.copy(),rgb))
        elif op==b'Q': mat,rgb=stack.pop()
        elif op==b'rg':rgb=[float(v) for v in args]
        elif op==b'cm':
            a,b,c,d,e,f=map(float,args)
            m=np.array([[a,c,e],[b,d,f],[0,0,1]])
            mat=mat@m
        elif op==b'Do':
            p=mat@np.array([0,0,1])
            out.append({'name':str(args[0]),'x':float(p[0]),'y':float(p[1]),'rgb':rgb})
    return out

def extract(name):
    page=pdfplumber.open(ROOT/name).pages[0]
    out={'name':name,'page_size':[page.width,page.height],'panels':[]}
    for a in axes(page):
        tx,ty=ticks(page,a,'x'),ticks(page,a,'y')
        if not ty['fit']:
            for other in out['panels']:
                if abs(a['y0']-other['bbox']['y0'])<.001 and abs(a['y1']-other['bbox']['y1'])<.001 and other['y']['fit']:
                    ty=other['y'];break
        p={'bbox':{k:a[k] for k in ['x0','x1','y0','y1']},'x':tx,'y':ty,'bars':[],'curves':[],'markers':[]}
        bars=[r for r in page.rects if not white(r['non_stroking_color']) and r['width']>1 and r['width']<a['width']*.85 and a['x0']-.01<=r['x0']<r['x1']<=a['x1']+.01 and a['y0']-.01<r['y1']<=a['y1']+.01]
        if ty['fit']:
            for r in sorted(bars,key=lambda r:r['x0']):
                cx=(r['x0']+r['x1'])/2
                err=[l for l in page.lines if abs(l['x0']-cx)<.002 and l['width']<1e-5 and l['height']>0 and l['y0']>a['y0'] and l['y1']<a['y1'] and l['y0']<r['y1']<l['y1']]
                sd=None
                if err:sd=(convert(ty,err[0]['y1'])-convert(ty,err[0]['y0']))/2
                p['bars'].append({'pixel_x':cx,'value':float(convert(ty,r['y1'])),'sd':float(sd) if sd is not None else None,'color':r['non_stroking_color'],'rect':{k:r[k] for k in ['x0','x1','y0','y1']}})
        if tx['fit'] and ty['fit']:
            for c in page.curves:
                if c['fill'] or len(c['pts'])<3 or c['width']<5:continue
                pts=np.array(c['pts']);px,py=pts[:,0],page.height-pts[:,1]
                if min(px)<a['x0']-.01 or min(px)>a['x1']+.01 or min(py)<a['y0']-.01 or max(py)>a['y1']+.01:continue
                p['curves'].append({'color':c['stroking_color'],'points':np.column_stack([convert(tx,px),convert(ty,py)]).tolist()})
            for m in marker_calls(ROOT/name):
                if a['x0']<=m['x']<=a['x1'] and a['y0']<=m['y']<=a['y1']:
                    errs=[l for l in page.lines if l['width']<1e-5 and abs(l['x0']-m['x'])<.001 and a['y0']<l['y0']<m['y']<l['y1']<a['y1']]
                    sd=(convert(ty,errs[0]['y1'])-convert(ty,errs[0]['y0']))/2 if errs else None
                    p['markers'].append({**m,'data_x':float(convert(tx,m['x'])),'data_y':float(convert(ty,m['y'])),'sd':float(sd) if sd is not None else None})
        out['panels'].append(p)
    return out

if __name__=='__main__':
    names=['fig_1.pdf','rq2_eff_v13.pdf','cost_stability.pdf','conflict2.pdf','scale2.pdf','curve.pdf','rq4_scatter.pdf','rq3b.pdf','app_heat.pdf']
    all_data={n:extract(n) for n in names}
    (WORK/'extracted.json').write_text(json.dumps(all_data,indent=2))
    for n,v in all_data.items():
        print(n)
        for i,p in enumerate(v['panels']):
            print(i,'axis',p['bbox'],'x',p['x'],'y',p['y'],'bars',len(p['bars']),'curves',[len(c['points']) for c in p['curves']],'markers',len(p['markers']))
