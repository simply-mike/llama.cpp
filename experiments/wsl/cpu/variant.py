from pathlib import Path
import sys,difflib
src=Path(sys.argv[1]).read_text()
assert 'ne11 == n_ids &&' not in src
fn='ggml_compute_forward_mul_mat_id'
i=src.index('static void '+fn+'(')
j=src.index('\n}',i)+2
old=src[i:j]
mark='                    size_t bs = ggml_blck_size(vec_dot_type);'
assert old.count(mark)==1
if sys.argv[2]=='gate':
    skip="""                    if (ne11 == 1) {
                        int64_t route = 0;
                        while (route < n_ids && *(const int32_t *) ((const char *) ids->data + i12*ids->nb[1] + route*ids->nb[0]) == -1) {
                            ++route;
                        }
                        if (route == n_ids) {
                            continue;
                        }
                    }
"""
    trial=old.replace(mark,skip+mark)
else:
    branch = Path(sys.argv[4]).read_text()
    start = branch.index('static void '+fn+'(')
    trial = branch[start:branch.index('\n}', start)+2]
    if trial == old or 'ne11 == n_ids &&' not in trial:
        sys.exit("Expected the skip-inactive implementation on this branch")
file='ggml/src/ggml-cpu/ggml-cpu.c'
Path(sys.argv[2]+'.patch').write_text(''.join(difflib.unified_diff(src.splitlines(True),src.replace(old,trial).splitlines(True),'a/'+file,'b/'+file)))
both=src[:j]+'\nint mmid_trial = 0;\n'+trial.replace(fn+'(',fn+'_trial(')+src[j:]
call=fn+'(params, tensor);'
assert both.count(call)==1
both=both.replace(call,'if (mmid_trial) '+fn+'_trial(params, tensor); else '+call)
Path(sys.argv[3]).write_text(both)
