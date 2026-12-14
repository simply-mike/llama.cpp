"""Fixed-token comparison. Fit only story runs, evaluate only code runs."""
import csv,random,statistics as st
from collections import defaultdict, Counter
import upstream as u

def save(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def pick(cost,grid):
    best=min(cost[s] for s in grid)
    return min(s for s in grid if cost[s]<=1.05*best)

def fit_time(rows):
    # Profile a ratio and overlap, then fit intercept, slope and split cost.
    y=[r['ms']/r['tokens'] for r in rows]
    best=float('inf')
    chosen=None
    for i in range(-24,25):
        ratio=2**(i/8)
        for j in range(11):
            p=j/10
            x=[a+ratio*b-p*min(a,ratio*b) for a,b in [(r['up_gib'],r['cpu_gib']) for r in rows]]
            split=[float(r['share']>0) for r in rows]
            for keep in (1,0):
                mat=[[1,a,b][:2+keep] for a,b in zip(x,split)]
                try: coef=u.solve(mat,y)
                except SystemExit: continue
                base,slope,extra=(coef+[0])[:3]
                if slope<=0 or extra<0:continue
                if base<.2*min(y):
                    base=.2*min(y)
                    try: coef=u.solve([r[1:] for r in mat],[v-base for v in y])
                    except SystemExit: continue
                    slope,extra=(coef+[0])[:2]
                    if slope<=0 or extra<0:continue
                pred=[base+slope*a+extra*b for a,b in zip(x,split)]
                err=sum((a-b)**2 for a,b in zip(y,pred))
                if err<best:
                    best=err
                    chosen=dict(base=base,up=slope,cpu=slope*ratio,split=extra,p=p)
    return chosen

def predict(m,a,b,s):
    if 'p' not in m:return u.model_ms(m,a,b,s)
    x,y=m['up']*a,m['cpu']*b
    return m['base']+x+y-m['p']*min(x,y)+m['split']*(s>0)

def main():
    data=list(csv.DictReader(open('sweep.csv')))
    assert len(data)==30*48
    unit=min(int(r['size']) for r in data)
    times=defaultdict(list)
    hashes=defaultdict(set)
    for r in data:
        if int(r['round'])<0:continue
        size=int(r['size']);s=round(float(r['share']),6)
        hashes[size==unit*2,r['step']].add((r['token'],r['hash']))
        if int(r['step'])>=16:times[size,s,int(r['round'])].append(float(r['ms']))
    assert len(times)==28 and all(len(x)==32 for x in times.values())
    print('different logit steps',sum(len(v)>1 for v in hashes.values()),'of',len(hashes))
    train=[];test={}; measured=[]
    traces=[u.read_trace(k+'.mct') for k in ('story','code')]
    for size,s in sorted(set((n,s) for n,s,i in times)):
        target=size==unit*2
        a,b=u.replay(traces[target],size,s,16)
        v=[st.mean(times[size,s,i]) for i in range(2)]
        mean=st.mean(v)
        measured.append(dict(size=size,share=s,ms1=v[0],ms2=v[1],ms=mean,up_gib=a,cpu_gib=b))
        if target:test[s]=(a,b,mean)
        else:train.append(dict(ms=mean,tokens=1,share=s,up_gib=a,cpu_gib=b))
    assert len(train)==6 and len(test)==8
    save('measured.csv',measured)
    stock=u.SHARES
    best=min(test,key=lambda s:test[s][2])
    print('observed best',best)
    rng=random.Random(384)
    output=[]
    for noise in [0,.03,.08]:
        for rep in range(1 if noise==0 else 40):
            noisy=[dict(r,ms=r['ms']*(1+rng.uniform(-noise,noise))) for r in train]
            m,errs,ok=u.fit(noisy)
            for name,model in [('stock',m),('time',fit_time(noisy))]:
                if not model:continue
                train_error=max(abs(predict(model,r['up_gib'],r['cpu_gib'],r['share'])/r['ms']-1) for r in noisy)
                valid=(name!='stock' or ok) and train_error<=.10
                pred={s:predict(model,a,b,s) for s,(a,b,ms) in test.items()}
                mape=st.mean(abs(pred[s]/test[s][2]-1) for s in test)
                if noise==0:print(name,model,valid,'cal max',train_error,'MAPE',mape)
                for grid,values in [('stock',stock),('extended',test)]:
                    chosen=pick(pred,values) if min(pred.values())>0 else None
                    output.append(dict(noise=noise,rep=rep,model=name,grid=grid,valid=valid,share=chosen,train_max=train_error,mape=mape,loss_pct=100*(1-test[best][2]/test[chosen][2]) if chosen!=None else None))
    save('predictions.csv',output)
    for noise in (0,.03,.08):
        for name in ('stock','time'):
            print(noise,name,Counter(r['share'] if r['valid'] else 'reject' for r in output if r['noise']==noise and r['grid']=='extended' and r['model']==name))
if __name__=='__main__':main()
