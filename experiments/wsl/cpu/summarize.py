import csv,statistics as st,sys
from collections import defaultdict
groups=defaultdict(list)
for path in sys.argv[1:]:
    for r in csv.DictReader(open(path)):
        groups[tuple(r[k] for k in ('threads','type','rows','batch','mask'))].append((float(r['base_us']),float(r['trial_us'])))
w=csv.writer(sys.stdout)
w.writerow('threads,type,rows,batch,mask,rounds,base_us,trial_us,saved_us,saved_pct,q1,q3,wins'.split(','))
for key,pairs in groups.items():
    pct=[100*(1-b/a) for a,b in pairs]
    q=st.quantiles(pct,n=4)
    cols=[st.median(v) for v in zip(*pairs)]+[st.median(a-b for a,b in pairs),q[1],q[0],q[2]]
    w.writerow([*key,len(pairs),*[round(v,3) for v in cols],sum(x>0 for x in pct)])
