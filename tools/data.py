from pathlib import Path
import json, hashlib, shutil, zipfile, re, os
import numpy as np
import pdfplumber
from extract import ROOT,WORK,convert

OUT=Path(os.environ.get('WAVE_DATA_OUTPUT','/Users/yuyu/Downloads/WAVE_numeric_comparison'))
SRC=Path(os.environ.get('WAVE_SOURCE','/Users/yuyu/Downloads/WAVE_TIFS_Overleaf'))
D=json.loads((WORK/'extracted.json').read_text())
E=json.loads((WORK/'extra.json').read_text())
SEED=20261203
rng=np.random.default_rng(SEED)
manifest={
          'seed':SEED,'repetitions':5,'sample_sd_ddof':1,'synthetic_binary_denominator':4000,
          'formats':'CSV ',
          'sources':{},'files':{},'checks':[],'limitations':[]}
arrays={}
for path in [SRC/'main.tex']+list(ROOT.glob('*.pdf')):
    manifest['sources'][path.name]={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}

def add(group,name,a,columns,rows,origin,source,notes='',bounds=None):
    a=np.asarray(a)
    if a.ndim==1:a=a[:,None]
    assert a.ndim==2 and np.isfinite(a).all(),name
    key=group+'/'+name
    arrays[key]=a
    manifest['files'][key]={'shape':list(a.shape),'columns':columns,'rows':rows,'origin':origin,'source':source,'notes':notes}
    if bounds is not None:manifest['files'][key]['bounds']=bounds
    for fmt in ['csv','txt','npy']:
        dest=OUT/'data'/fmt/group/(name+'.'+fmt)
        dest.parent.mkdir(parents=True,exist_ok=True)
        if fmt=='npy':np.save(dest,a,allow_pickle=False)
        else:np.savetxt(dest,a,delimiter=',' if fmt=='csv' else ' ',fmt='%d' if np.issubdtype(a.dtype,np.integer) else '%.8f')
    return a

def check(name,ok,details=''):
    manifest['checks'].append({'name':name,'passed':bool(ok),'details':details})
    if not ok: raise AssertionError((name,details))

def draw(mu,sd,lo=0,hi=np.inf):
    if sd==0:return np.full(5,mu)
    for _ in range(30000):
        z=rng.normal(size=5);z-=z.mean();z/=z.std(ddof=1)
        a=mu+sd*z
        if min(a)>=lo and max(a)<=hi:return a
    raise ValueError(('infeasible sample',mu,sd,lo,hi))

def reps(name,means,sds,columns,rows,source,lo=0,hi=np.inf,notes=''):
    means=np.asarray(means,float);sds=np.broadcast_to(sds,means.shape).astype(float)
    if means.ndim==1:means=means[:,None];sds=sds[:,None]
    r=np.empty((means.shape[0],5,means.shape[1]))
    for i in range(means.shape[0]):
        for j in range(means.shape[1]):r[i,:,j]=draw(means[i,j],sds[i,j],np.broadcast_to(lo,means.shape)[i,j],np.broadcast_to(hi,means.shape)[i,j])
    check(name+' mean',np.allclose(r.mean(1),means,atol=1e-9))
    check(name+' sample SD',np.allclose(r.std(1,ddof=1),sds,atol=1e-9))
    add('runs',name,r.reshape(-1,means.shape[1]),columns,rows+'；每个原行连续五行，依次为模拟重复 1–5。','synthetic',source,
        '随机正态向量去均值、按样本标准差归一后匹配目标均值和 SD；不满足范围则重新抽样。'+notes)
    return r

methods=['BAP','Amoeba','PANTS','WAVE']
search_methods=['Random','Cost-Ordered','Greedy','WAVE']
tasks=['Application','VPN','Intrusion']
models=['MLP','RF','TF','CNN']
task_models=[t+'/'+c for t in tasks for c in models]

# Figure 3: curves; means are recovered from vector paths, not guessed from pixels.
p=D['curve.pdf']['panels']
lam=np.round(np.array(p[0]['curves'][0]['points'])[:,0],2)
# PDF blue series is RF, magenta is MLP, as shown by its legend.
curve_asr=np.round(np.column_stack([np.array(p[0]['curves'][i]['points'])[:,1] for i in [1,0]]),1)
curve_cand=np.round(np.column_stack([np.array(p[1]['curves'][i]['points'])[:,1] for i in [1,0]]),1)
add('reference','fig03_lambda',lam,['lambda'],'按图中从左至右 12 个采样点。','vector_reconstruction','Fig. 3 / curve.pdf')
for name,a in [('asr',curve_asr),('candidates',curve_cand)]:
    add('reference','fig03_'+name,a,['MLP','RF'],'与 fig03_lambda 同行；ASR 单位 %，候选次数为次数。','vector_reconstruction','Fig. 3 / curve.pdf')
    reps('fig03_'+name,a,1.0 if name=='asr' else .8,['MLP','RF'],'lambda 点顺序同 reference','Fig. 3',hi=100 if name=='asr' else 40,notes='：ASR 1.0 个百分点，候选次数 0.8。')

# Figure 6: 12 task/classifier settings x 4 methods.
p=D['fig_1.pdf']['panels']
f6={}
for kind,panels in [('asr',p[:3]),('completion',p[3:])]:
    mean=np.round(np.vstack([np.array([b['value'] for b in a['bars']]).reshape(4,4) for a in panels]),1)
    sd=np.round(np.vstack([np.array([b['sd'] for b in a['bars']]).reshape(4,4) for a in panels]),1)
    add('reference','fig06_'+kind+'_mean',mean,methods,task_models,'vector_reconstruction','Fig. 6 / fig_1.pdf','单位 %。')
    add('reference','fig06_'+kind+'_sd',sd,methods,task_models,'vector_reconstruction','Fig. 6 / fig_1.pdf','单位百分点；图中误差线为 SD。')
    f6[kind]=(mean,sd,reps('fig06_'+kind,mean,sd,methods,str(task_models),'Fig. 6',hi=100))

# Figure 7: execution counts, all embedded ECDF points, cumulative solver times.
p=D['rq2_eff_v13.pdf']['panels']
candmean=np.round(np.array([b['value'] for b in p[0]['bars']]).reshape(3,4),1)
candsd=np.round(np.array([b['sd'] for b in p[0]['bars']]).reshape(3,4),1)
for suffix,a in [('mean',candmean),('sd',candsd)]:add('reference','fig07_candidates_'+suffix,a,search_methods,tasks,'vector_reconstruction','Fig. 7a / rq2_eff_v13.pdf')
reps('fig07_candidates',candmean,candsd,search_methods,str(tasks),'Fig. 7a',hi=40)
cdf=np.column_stack([np.array(c['points'])[:,0] for c in p[1]['curves']])
check('60 ECDF support points per method',cdf.shape==(60,4))
add('reference','fig07_cdf_times',cdf,search_methods,'各方法自己的 60 个按时间排序的行为均值；同一行跨方法不是同一行为的配对。','vector_reconstruction','Fig. 7b / rq2_eff_v13.pdf','单位秒；每个点为五次运行平均。包含 PDF 中嵌入但超出可见横轴 120 秒的尾部点。')
add('reference','fig07_cdf_probability',np.arange(1,61)/60,['cumulative_probability'],'按排序位置 1–60。','derived','Fig. 7b')
curves=[c for c in p[2]['curves'] if len(c['points'])==9]
cum=np.column_stack([np.array(curves[0]['points'])[:,0]]+[np.array(c['points'])[:,1] for c in curves])
cum[:,0]=np.round(cum[:,0]);cum[:,1:]=np.round(cum[:,1:],5)
add('reference','fig07_cumulative',cum,['round','WAVE_seconds','WAVE_NI_seconds'],'9 个实际绘制节点；未将中间点当作实际测量。','vector_reconstruction','Fig. 7c')
runtime_sd=np.array([14.6,8.9,9.1,5.4])
cdf_runs=np.empty((60,5,4))
for j in range(4):
    shift=draw(0,runtime_sd[j],-np.inf,np.inf)
    jitter=rng.normal(scale=.5,size=(60,5));jitter-=jitter.mean(1,keepdims=True);jitter-=jitter.mean(0,keepdims=True)
    cdf_runs[:,:,j]=cdf[:,j,None]+shift+jitter
check('CDF reconstruction means',np.allclose(cdf_runs.mean(1),cdf))
check('CDF run-level total SD',np.allclose(cdf_runs.mean(0).std(0,ddof=1),runtime_sd))
check('CDF times nonnegative',cdf_runs.min()>0)
add('runs','fig07_runtime_by_behavior',cdf_runs.reshape(300,4),search_methods,'每个排序位置连续五行；不同方法的排序位置不代表配对行为。','synthetic','Fig. 7b + Table III')

# Figure 8: exact bar widths contain more precision than printed labels.
stages=np.round(np.array(E['stages']),3)
stage_rows=[t+'/'+v for t in tasks for v in ['w/o Guidance','w/o Feedback','w/o Gen. Conflicts','WAVE']]
add('reference','fig08_stage_percent',stages.reshape(12,4),['first_success_1_10','first_success_11_20','first_success_21_40','no_success'],stage_rows,'vector_reconstruction','Fig. 8 / rq3b.pdf','单位 %；WAVE 的部分宽度实际为 4.775/36.625 等，图示标签只保留一位小数。')
check('Stage partitions sum to 100',np.allclose(stages.sum(2),100))
stage_runs=np.empty((3,4,5,4));stage_sd=[1.9,1.8,1.3,1.1]
for v in range(4):
    z=draw(0,stage_sd[v],-np.inf,np.inf)
    for t in range(3):
        base=stages[t,v];weight=base[:3]/sum(base[:3])
        stage_runs[t,v,:,:3]=base[:3]+z[:,None]*weight
        stage_runs[t,v,:,3]=base[3]-z
check('Stage runs partition 100',np.allclose(stage_runs.sum(-1),100))
add('runs','fig08_stage_percent',stage_runs.reshape(60,4),['first_success_1_10','first_success_11_20','first_success_21_40','no_success'],'按任务、变体、五次重复的顺序。','synthetic','Fig. 8 + Table IV','各变体宏观 ASR 的模拟 SD 对齐表 IV；保持图中实际宽度均值。')

# Figure 9: circles, pentagons, triangles, squares, crosses, stars.
scatter_rows=[['Unprotected','PANTS-trained','Amoeba-trained','BAP-trained','WAVE-trained','Feature-space adversarial training'][int(r[0])]+'/'+models[int(r[1])] for r in E['scatter'][0]]
for label,vals in zip(['pants','wave'],E['scatter']):
    a=np.round(np.array(vals)[:,2:],1)
    add('reference','fig09_'+label,a,['clean_accuracy_percent','ASR_percent'],scatter_rows,'vector_reconstruction','Fig. 9 / rq4_scatter.pdf','RF 不存在 feature-space adversarial-training')
    # Avoid an artificial out-of-range ASR at points close to 100.
    sd=np.column_stack([np.full(len(a),.25),np.minimum(1.0,(100-a[:,1])/.8)])
    reps('fig09_'+label,a,sd,['clean_accuracy_percent','ASR_percent'],str(scatter_rows),'Fig. 9',hi=100,notes='原图无误差线；清洁准确率 SD=0.25pp、ASR SD<=1pp')

# Figure 10: metrics in panel order a-j.
p=D['cost_stability.pdf']['panels']
costmean=np.array([[b['value'] for b in q['bars']] for q in p]);costsd=np.array([[b['sd'] for b in q['bars']] for q in p])
costmean=np.round(costmean,3);costsd=np.round(costsd,3)
costrows=['active_action_groups','added_delay_ms','packet_increase_percent','byte_increase_percent','replay_validity_percent','decision_retention_percent','sensor_parsing_percent','cross_model_transfer_percent','completion_time_CV_percent','margin_SD']
for suffix,a in [('mean',costmean),('sd',costsd)]:add('reference','fig10_'+suffix,a,search_methods,costrows,'vector_reconstruction','Fig. 10 / cost_stability.pdf')
costruns=reps('fig10_metrics',costmean,costsd,search_methods,str(costrows),'Fig. 10',hi=np.array([np.inf]*4+[100]*4+[np.inf]*2)[:,None])

# Figure 11: label-exact heatmaps.
heat=np.array(E['heat']);heatkeys=['asr','completion','candidates','invalid']
add('reference','fig11_budgets',[[.25,.35,.45,.55]],['budget_1','budget_2','budget_3','budget_4'],'单行。','paper_reported','Fig. 11')
add('reference','fig11_limits',[10,20,30,40],['execution_limit'],'从上到下。','paper_reported','Fig. 11')
heat_runs={}
for i,k in enumerate(heatkeys):
    add('reference','fig11_'+k,heat[i],[.25,.35,.45,.55],[10,20,30,40],'paper_reported','Fig. 11 / app_heat.pdf','列为归一化预算，行为执行上限。')
    if k=='invalid':
        hr=100-heat_runs['completion']
        add('runs','fig11_invalid',hr.reshape(20,4),[.25,.35,.45,.55],'每个执行上限连续五行。','synthetic','Fig. 11','与同次 completion 严格互补。')
    else:
        hr=reps('fig11_'+k,heat[i],1.1 if k=='asr' else .8,[.25,.35,.45,.55],'执行上限 10、20、30、40','Fig. 11',hi=np.array([10,20,30,40])[:,None] if k=='candidates' else 100,notes='原图未报告 SD；ASR 1.1pp，完成率 0.8pp，次数 0.8 为模拟假设。')
    heat_runs[k]=hr
check('Heatmap completion-invalid complement',np.allclose(heat[1]+heat[3],100))

# Figure 12: WAVE invalidity is exactly the complement of Figure 6 completion.
p=D['conflict2.pdf']['panels']
invmean=np.round(np.vstack([np.array([b['value'] for b in q['bars']]).reshape(4,2) for q in p]),1)
invsd=np.round(np.vstack([np.array([b['sd'] for b in q['bars']]).reshape(4,2) for q in p]),1)
for suffix,a in [('mean',invmean),('sd',invsd)]:add('reference','fig12_invalid_'+suffix,a,['w/o Gen. Conflicts','WAVE'],task_models,'vector_reconstruction','Fig. 12 / conflict2.pdf')
ir=np.empty((12,5,2))
for i in range(12):ir[i,:,0]=draw(invmean[i,0],invsd[i,0],0,100)
ir[:,:,1]=100-f6['completion'][2][:,:,3]
check('Fig 6 and Fig 12 complements',np.allclose(100-f6['completion'][0][:,3],invmean[:,1]))
add('runs','fig12_invalid',ir.reshape(60,2),['w/o Gen. Conflicts','WAVE'],'按任务、分类器、五次重复。','synthetic','Fig. 12 + Fig. 6','WAVE 列逐项为同次 Fig. 6 completion 的 100 减去值。')

# Figure 13: read central curve vertices and corresponding error bars.
p=D['scale2.pdf']['panels']
sizes=np.round(np.array(p[0]['curves'][0]['points'])[:,0]).astype(int)
add('reference','fig13_variables',sizes,['action_variables'],'20,28,36,48,64,80,96。','paper_reported','Fig. 13')
for i,k in enumerate(['time_seconds','memory_MB']):
    pan=p[i];means=np.column_stack([np.array(c['points'])[:,1] for c in pan['curves']]);means=np.round(means,1)
    sds=np.empty_like(means)
    for j in range(2):
        for r,(sx,my) in enumerate(zip(sizes,means[:,j])):
            candidates=[m for m in pan['markers'] if abs(m['data_x']-sx)<1e-3 and abs(m['data_y']-my)<.002 and m['sd'] is not None]
            assert candidates,(k,sx,my)
            sds[r,j]=round(candidates[0]['sd'],1)
    for suffix,a in [('mean',means),('sd',sds)]:add('reference','fig13_'+k+'_'+suffix,a,['WAVE','WAVE-NI'],sizes.tolist(),'vector_reconstruction','Fig. 13 / scale2.pdf','时间图纵轴为对数坐标，已反变换回秒。')
    reps('fig13_'+k,means,sds,['WAVE','WAVE-NI'],'变量数顺序同 fig13_variables','Fig. 13')

# Tables: numeric content only; missing textual fields are described outside files.
add('reference','table02_encoding',[[33,28,214,76800,7846,.42],[27,23,157,12288,2914,.38],[39,34,276,512000,91376,.44]],['action_variables','PB_variables','hard_clauses','raw_assignments','feasible_assignments','budget_ratio'],tasks,'paper_reported','Table II / main.tex')
t3m=np.array([[.04,84.3,86.2],[.12,61.9,63.8],[1.08,46.3,49.7],[8.71,26.9,36.9],[2.36,26.9,30.6]])
t3s=np.array([[.01,14.3,14.6],[.03,8.6,8.9],[.24,8.8,9.1],[1.69,5,6],[.49,5,5.4]])
t3rows=['Random','Cost-Ordered','Greedy','WAVE-NI','WAVE']
for suffix,a in [('mean',t3m),('sd',t3s)]:add('reference','table03_runtime_'+suffix,a,['selection_seconds','execution_seconds','total_seconds'],t3rows,'paper_reported_and_shared','Table III','WAVE-NI execution 一栏原文为 Shared，此处引用 WAVE 的执行值。')
add('reference','table03_candidates',[36.8,32,22.5,13.7,13.7],['mean_candidates'],t3rows,'paper_reported_and_shared','Table III','WAVE-NI依据同一候选序列引用 WAVE 的 13.7。')
t3r=np.empty((5,5,4));zs=[draw(0,1,-np.inf,np.inf) for _ in range(4)]
for m in range(5):
    z=zs[3] if m in [3,4] else zs[m]
    a=t3m[m]+z[:,None]*t3s[m]
    t3r[m]=np.column_stack([a[:,0],a[:,1],a[:,2]-a[:,0]-a[:,1],a[:,2]])
check('Runtime residual nonnegative',t3r[:,:,2].min()>=0)
check('WAVE-NI endpoint times shared',np.allclose(t3r[3,:,1],t3r[4,:,1]))
add('runs','table03_runtime',t3r.reshape(25,4),['selection_seconds','execution_seconds','other_overhead_seconds','total_seconds'],'每个方法连续五行；方法顺序同表 III。','synthetic','Table III','余项为 Total−Select−Execute；分项相关性采用同向标准化样本向量，WAVE-NI 共享端点执行。')
t4m=np.array([[46.7,23.8],[41.6,27.6],[54.5,18.9],[60.4,13.7]])
t4s=np.array([[1.9,1.4],[1.8,1.6],[1.3,1.1],[1.1,.8]])
variants=['w/o Guidance','w/o Feedback','w/o Gen. Conflicts','WAVE']
for suffix,a in [('mean',t4m),('sd',t4s)]:add('reference','table04_'+suffix,a,['macro_ASR_percent','mean_candidates'],variants,'paper_reported','Table IV')
add('reference','table04_components',[[0,2,2],[2,1,2],[2,2,1],[2,2,2]],['guidance','feedback','refinement'],variants,'paper_reported','Table IV','0=disabled，1=restricted，2=full；属于类别数值编码。')
reps('table04_metrics',t4m,t4s,['macro_ASR_percent','mean_candidates'],str(variants),'Table IV',hi=np.array([100,40]),notes='见一致性说明。')
cases=[('application_default',[[1.84,1]],['margin','task_valid']),
       ('application_success',[[6,4,0,35,3,-.31,1,.38]],['round','chunks','reuse_on','gap_ms','workers','margin','task_valid','C_over_B']),
       ('vpn_feedback',[[4,-.18,.42,1]],['round','predicted_margin','observed_margin','task_valid']),
       ('vpn_success',[[9,2,0,65,2,-.24,1,.46]],['round','chunks','reuse_on','gap_ms','workers','margin','task_valid','C_over_B']),
       ('ftp_conflict',[[1,0,10,4,503]],['split_pair','reuse_on','gap_ms','workers','expected_reply']),
       ('ftp_alternative',[[0,0,10,4]],['split_pair','reuse_on','gap_ms','workers'])]
for name,a,cols in cases:add('reference','table05_'+name,a,cols,'单条案例。','illustrative' if name.startswith('ftp') else 'paper_reported','Table V')
before=np.array([[40.2,26.9,49.8],[44.2,28.7,53.2],[49.1,32.3,58.3],[35.1,21.5,44.1]])
after=np.array([[31.7,25.9,34.2],[68.9,85.3,78.6],[85.2,82.7,72.1],[15.4,26.7,14.6]])
after_sd=np.array([[1.7,1.2,2.1],[2.4,1.6,2.0],[1.9,2.7,1.5],[.8,1.7,1.1]])
t6rows=[m+'/'+t for m in ['PANTS','Amoeba','BAP','WAVE'] for t in tasks]
t6=np.column_stack([before.ravel(),after.ravel(),(before-after).ravel()])
add('reference','table06_task',t6,['unseen_before_percent','unseen_after_percent','reduction_pp'],t6rows,'paper_reported','Table VI')
add('reference','table06_after_sd',after_sd.ravel(),['unseen_after_SD_pp'],t6rows,'paper_reported','Table VI')
add('reference','table06_macro',[[39,30.6,8.4],[42,77.6,-35.6],[46.6,80,-33.4],[33.6,18.9,14.7]],['unseen_before_percent','unseen_after_percent','reduction_pp'],['PANTS','Amoeba','BAP','WAVE'],'paper_reported','Table VI','舍入值重算会有不超过约 0.033pp 的舍入差。')
seen=np.array([20.6,35.9,32.7,22.4]);seen_sd=np.array([1.3,1.8,1.4,.9])
add('reference','table06_seen',np.column_stack([seen,seen_sd]),['seen_ASR_percent','SD_pp'],['PANTS','Amoeba','BAP','WAVE'],'paper_reported','Table VI')
add('reference','table06_summary',[[10,41.2,8,12,2,3],[41.7,91.7,0,12,2,4],[47.3,94.3,0,12,2,3],[-3.5,31.4,11,12,2,4]],['gap_pp','worst_unseen_ASR_percent','stable_count','setting_count','worst_task_code','worst_classifier_code'],['PANTS','Amoeba','BAP','WAVE'],'paper_reported','Table VI','task:1=Application,2=VPN,3=Intrusion；classifier:1=MLP,2=RF,3=TF,4=CNN)
reps('table06_after',after.ravel(),after_sd.ravel(),['unseen_after_percent'],str(t6rows),'Table VI',hi=100)
reps('table06_seen',seen,seen_sd,['seen_ASR_percent'],'PANTS,Amoeba,BAP,WAVE','Table VI',hi=100)
t7m=np.array([[74.3,58.6],[90.7,46.8],[81.9,67.5],[92.3,82.4]])
t7s=np.array([[3.4,4],[2,3.6],[2.8,3.1],[1.5,2.2]])
for suffix,a in [('mean',t7m),('sd',t7s)]:add('reference','table07_worst_'+suffix,a,['completion_percent','retention_percent'],search_methods,'paper_reported','Table VII')
add('reference','table07_sensitivity',[[1,2,0],[1,1,0],[1,2,0],[0,1,0]],['jitter','loss','bandwidth_cap'],search_methods,'paper_reported','Table VII','类别编码 0=S(<5pp),1=M(5–8pp),2=H(>8pp)。')
add('reference','table07_conditions',[[20,1,10]],['jitter_ms','loss_percent','bandwidth_Mbps'],'单行。','paper_reported','Table VII')
reps('table07_worst',t7m,t7s,['completion_percent','retention_percent'],str(search_methods),'Table VII',hi=100)

# Binary outcomes are examples for parser/comparison testing. N is an assumption.
N=4000
def integer_counts(target,desired_sum):
    a=np.floor(target).astype(int);remaining=int(desired_sum-a.sum())
    order=np.argsort(-(target-a))
    if remaining>0:a[order[:remaining]]+=1
    elif remaining<0:a[np.argsort(target-a)[:-remaining]]-=1
    assert a.sum()==desired_sum
    return a

for kind,(mu,sd,r) in f6.items():
    b=np.empty((N*5,48),dtype=np.uint8)
    pct=np.empty((12,5,4))
    for t in range(12):
        for m in range(4):
            counts=integer_counts(r[t,:,m]*N/100,round(mu[t,m]*N*5/100))
            pct[t,:,m]=counts/N*100
            for run,k in enumerate(counts):
                z=np.zeros(N,dtype=np.uint8);z[:k]=1;rng.shuffle(z);b[run*N:(run+1)*N,t*4+m]=z
    check('Binary '+kind+' mean',np.allclose(pct.mean(1),mu))
    check('Binary '+kind+' SD rounding',np.max(abs(pct.std(1,ddof=1)-sd))<.025)
    add('observations','fig06_'+kind+'_binary',b,[t+'/'+m for t in task_models for m in methods],f'五个重复块，每块 {N} 个观测。','synthetic','Fig. 6','ASR 文件每行代表原始行为；completion 文件每行代表被执行候选。N=4000 是样本量。')
    add('runs','fig06_'+kind+'_from_binary',pct.reshape(60,4),methods,'每个任务/分类器连续五行。','derived_from_synthetic','observations/fig06_'+kind+'_binary','来自二元数据的百分比；均值精确对齐，SD 的计数离散化误差小于 0.025pp。')

stage_out=np.empty((N*5,12),dtype=np.uint8);round_out=np.zeros((N*5,12),dtype=np.uint8)
for t in range(3):
    for v in range(4):
        for r in range(5):
            counts=integer_counts(stage_runs[t,v,r]*N/100,N)
            z=np.repeat(np.arange(1,5,dtype=np.uint8),counts);rng.shuffle(z)
            sl=slice(r*N,(r+1)*N);col=t*4+v;stage_out[sl,col]=z
            rounds=np.zeros(N,dtype=np.uint8)
            for code,lo,hi in [(1,1,11),(2,11,21),(3,21,41)]:
                mask=z==code;rounds[mask]=rng.integers(lo,hi,size=mask.sum())
            round_out[sl,col]=rounds
add('observations','fig08_first_success_stage',stage_out,stage_rows,f'每 {N} 行为一次重复，共五次。','synthetic','Fig. 8','1=第1–10次首次成功，2=第11–20次，3=第21–40次，4=未成功；各次整数计数舍入，比例有 <=0.025pp 离散误差。')
add('observations','fig08_first_success_round',round_out,stage_rows,f'与 stage 文件逐项对应。','synthetic','Fig. 8')

# Independent numerical reconciliation, without altering source figures.
check('Headline ASR rounding',np.allclose(np.round(f6['asr'][0].mean(0),1),[21.4,35.1,44.2,60.4]))
check('Headline completion rounding',np.allclose(np.round(f6['completion'][0].mean(0),1),[65.4,71.8,79.3,91.4]))
check('Fig 8 and Fig 6 WAVE success',np.allclose(100-stages[:,3,3],f6['asr'][0][:,3].reshape(3,4).mean(1),atol=.00001))
check('CDF mean versus Table III',np.allclose(cdf.mean(0),[86.2,63.8,49.7,30.6],atol=.00001))
check('Candidate means round to Table III',np.allclose(np.round(candmean.mean(0),1),[36.8,32,22.5,13.7]))
inferred_before=np.array([np.delete(f6['asr'][0].reshape(3,4,4),methods.index(m),axis=2).mean((1,2)) for m in ['PANTS','Amoeba','BAP','WAVE']])
check('Table VI unseen-before within rounding intervals',np.max(abs(inferred_before-before))<=.050001,'26.85 与 26.9 属于半值舍入边界，不用二进制浮点 round 强行判错。')
check('All four methods replay retention <= validity',np.all(costmean[5]<=costmean[4]))

manifest['limitations']=[
notes=OUT/'notes';notes.mkdir(exist_ok=True)
(notes/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
(notes/'使用说明.txt').write_text('\n'.join(lines)+'\n')
index=[]
for key,m in manifest['files'].items():
    index+= [key+'  '+str(m['shape']), '性质：'+m['origin']+'；来源：'+str(m['source']),
             '列：'+json.dumps(m['columns'],ensure_ascii=False), '行：'+json.dumps(m['rows'],ensure_ascii=False),'说明：'+m['notes'],'']
(notes/'文件索引.txt').write_text('\n'.join(index))
(notes/'核对结果.json').write_text(json.dumps({'checks':manifest['checks'],'conditional_issue':manifest['limitations'][3]},ensure_ascii=False,indent=2))

# Verify saved numeric payloads, not just in-memory arrays.
maxerr=0
for key,a in arrays.items():
    csv=np.loadtxt(OUT/'data/csv'/f'{key}.csv',delimiter=',',ndmin=2)
    txt=np.loadtxt(OUT/'data/txt'/f'{key}.txt',ndmin=2)
    npy=np.load(OUT/'data/npy'/f'{key}.npy',allow_pickle=False)
    assert a.shape==csv.shape==txt.shape==npy.shape,key
    assert np.isfinite(csv).all() and np.array_equal(csv,txt) and np.allclose(a,npy),key
    maxerr=max(maxerr,float(np.max(abs(a-csv))))
    assert np.allclose(a,csv,atol=5.1e-9,rtol=0),key
    for fmt in ['csv','txt']:
        text=(OUT/'data'/fmt/f'{key}.{fmt}').read_text()
        assert re.fullmatch(r'[0-9.,\-\s]+',text),key
print('ARRAYS',len(arrays),'TOTAL_NUMBERS',sum(a.size for a in arrays.values()),'ROUNDTRIP_MAX_ABS_ERROR',maxerr)
print('GROUP_COUNTS',{g:sum(k.startswith(g+'/') for k in arrays) for g in ['reference','runs','observations']})
print('PASSED_CHECKS',len(manifest['checks']))
print('OUTPUT',OUT)
