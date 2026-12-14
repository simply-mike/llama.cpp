import csv,re,statistics as st
import upstream as u
from static_test import save
rows=list(csv.DictReader(open('sweep.csv')))
assert len(rows)==1440
logs=re.findall(r'ubatch <= 8: hits = (\d+), misses = (\d+) \((\d+) on the CPU\).*?uploaded = ([0-9.]+) MiB',open('sweep.log',errors='replace').read())
if len(logs)!=30:
    raise SystemExit(f'Expected 30 cache summaries, found {len(logs)}. Check sweep.log and the CUDA execution path.')
traces=[u.read_trace(x+'.mct') for x in ('story','code')]
output=[]
for i in range(2,16):
    ref=rows[i*48:(i+1)*48]
    j=31-i
    rep=rows[j*48:(j+1)*48]
    assert logs[i]==logs[j]
    assert all(all(a[k]==b[k] for k in ('size','share','step','token','hash')) for a,b in zip(ref,rep))
    ids=rows[48*(i>=8):][:48]
    assert all(a['token']==b['token'] for a,b in zip(ref,ids))
    s=float(ref[0]['share'])
    size=int(ref[0]['size'])
    up,cpu=u.replay(traces[i>=8],size,s,0)
    output.append(dict(size=size,share=s,log_mib=float(logs[i][3]),replay_mib=up*48*1024,
        diff_pct=100*(up*48*1024/float(logs[i][3])-1)))
save('validate.csv',output)
print('max abs upload diff %',max(abs(x['diff_pct']) for x in output))
