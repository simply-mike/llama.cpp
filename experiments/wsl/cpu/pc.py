"""Run via experiments/run.sh on an AVX2 or ARM64 host, without a model or CUDA."""
import os, platform, subprocess, sys
from pathlib import Path
from tempfile import TemporaryDirectory
root=Path(__file__).resolve().parent
os.chdir(sys.argv[1])
def run(*cmd, **kw):
    subprocess.run(list(map(str,cmd)),check=True,**kw)
arch = platform.machine().lower()
if arch in ("arm64", "aarch64"):
    target = "arm64"
elif arch in ("amd64", "x86_64"):
    target = "avx2"
    if os.name == "nt":
        import ctypes
        supported = ctypes.windll.kernel32.IsProcessorFeaturePresent(40)
    else:
        supported = "avx2" in Path("/proc/cpuinfo").read_text()
    if not supported:
        sys.exit("AVX2 unavailable")
else:
    sys.exit("Native x86-64 AVX2 or ARM64 required")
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
    run('cmake','-S',p,'-B',build,'-DCMAKE_BUILD_TYPE=Release','-DBUILD_SHARED_LIBS=OFF','-DGGML_NATIVE=OFF',f"-DGGML_AVX2={'ON' if target == 'avx2' else 'OFF'}",'-DGGML_METAL=OFF','-DGGML_ACCELERATE=OFF','-DGGML_OPENMP=OFF','-DGGML_BLAS=OFF','-DGGML_CUDA=OFF')
    file=source/'ggml/src/ggml-cpu/ggml-cpu.c'
    orig=p/'original.c'
    orig.write_bytes(Path(sys.argv[2]).read_bytes())
    for name in ('down','gate'):
        run(sys.executable,root/'variant.py',orig,name,file,root.parents[2]/'ggml/src/ggml-cpu/ggml-cpu.c',cwd=p)
        run('cmake','--build',build,'--target','bench','--config','Release','-j','4')
        exe=next(build.rglob('bench.exe' if os.name=='nt' else 'bench'))
        for threads in (4,1):
            with open(f'{target}-{name}-{threads}.csv','w') as f:
                run(exe,threads,name,stdout=f)
run(sys.executable,root/'summarize.py',*sorted(Path.cwd().glob(f'{target}-*.csv')))
