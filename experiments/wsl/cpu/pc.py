"""Run from this directory on a native x86-64 AVX2 host, without a model or CUDA."""
import os, platform, subprocess, sys
from pathlib import Path
from tempfile import TemporaryDirectory
root=Path(__file__).resolve().parent
os.chdir(sys.argv[1])
def run(*cmd, **kw):
    subprocess.run(list(map(str,cmd)),check=True,**kw)
if platform.machine().lower() not in ('amd64','x86_64'):
    sys.exit('Native x86-64 with AVX2 required')
if os.name=='nt':
    import ctypes
    if not ctypes.windll.kernel32.IsProcessorFeaturePresent(40):
        sys.exit('AVX2 unavailable')
elif 'avx2' not in Path('/proc/cpuinfo').read_text():
    sys.exit('AVX2 unavailable')
with TemporaryDirectory() as d:
    p=Path(d)
    source=p/'src'
    import shutil
    shutil.copytree(root.parents[2]/'ggml',source/'ggml')
    (p/'CMakeLists.txt').write_text("""cmake_minimum_required(VERSION 3.20)
project(mmid C CXX ASM)
add_subdirectory(src/ggml)
add_executable(bench bench.cpp)
target_compile_features(bench PRIVATE cxx_std_17)
target_link_libraries(bench PRIVATE ggml-cpu ggml-base)
""")
    (p/'bench.cpp').write_bytes((root/'bench.cpp').read_bytes())
    build=p/'build'
    run('cmake','-S',p,'-B',build,'-DCMAKE_BUILD_TYPE=Release','-DBUILD_SHARED_LIBS=OFF','-DGGML_NATIVE=OFF','-DGGML_AVX2=ON','-DGGML_OPENMP=OFF','-DGGML_BLAS=OFF','-DGGML_CUDA=OFF')
    file=source/'ggml/src/ggml-cpu/ggml-cpu.c'
    orig=p/'original.c'
    orig.write_bytes(file.read_bytes())
    for name in ('down','gate'):
        run(sys.executable,root/'variant.py',orig,name,file,cwd=p)
        run('cmake','--build',build,'--target','bench','--config','Release','-j','4')
        exe=next(build.rglob('bench.exe' if os.name=='nt' else 'bench'))
        for threads in (4,1):
            with open(f'avx2-{name}-{threads}.csv','w') as f:
                run(exe,threads,name,stdout=f)
run(sys.executable,root/'summarize.py',*sorted(Path.cwd().glob('avx2-*.csv')))
