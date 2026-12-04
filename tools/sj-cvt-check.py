# sj-cvt-check.py - S16.819 (D325). Reproduce the proof that the rewritten *_trans4_ns repack kernels move the
# same bytes as the upstream ones: cut both versions of the kernels out of cvt.cl (upstream = git HEAD of the
# engine source, new = working tree), compile sj-cvt-check.cpp with MSVC, run it. Exit code 0 = all the same.
#
#   python -I sj-cvt-check.py [--src %LOCALAPPDATA%\SovereignJarvis\llama-src\b11549] [--out <scratch dir>]
import argparse, os, subprocess, sys, tempfile

here = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--src', default=os.path.join(os.environ.get('LOCALAPPDATA', ''), 'SovereignJarvis', 'llama-src', 'b11549'))
ap.add_argument('--out', default=os.path.join(tempfile.gettempdir(), 'sj-cvt-check'))
ap.add_argument('--s819', default=None)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

rel = 'ggml/src/ggml-opencl/kernels/cvt.cl'
old = subprocess.run(['git', '-C', a.src, 'show', 'HEAD:' + rel], capture_output=True, check=True).stdout.decode('utf-8')
new = open(os.path.join(a.src, rel), encoding='utf-8', newline='').read()

NAMES = ['q4_0', 'q4_1', 'q5_0', 'q5_1', 'q4_k', 'q5_k', 'q6_k', 'mxfp4']

def span(text, name):
    k = text.index('kernel void ' + name + '(')
    o = text.index('{', k)
    d = 0
    for i in range(o, len(text)):
        if text[i] == '{':
            d += 1
        elif text[i] == '}':
            d -= 1
            if d == 0:
                return text[k:i + 1]
    raise SystemExit('unbalanced ' + name)

def extract(text, helpers):
    text = text.replace('\r\n', '\n')
    parts = []
    if helpers:
        b = text.index('kernel void kernel_convert_block_q4_0_trans4_ns(')
        parts.append(text[text.index('// \u2605Sovereign S16.819 ---'):b])
    for n in NAMES:
        parts.append(span(text, 'kernel_convert_block_%s_trans4_ns' % n))
        parts.append(span(text, 'kernel_restore_block_%s_trans4_ns' % n))
    return '\n\n'.join(parts) + '\n'

open(os.path.join(a.out, 'old.inc'), 'w', encoding='utf-8', newline='\n').write(extract(old, False))
open(os.path.join(a.out, 'new.inc'), 'w', encoding='utf-8', newline='\n').write(extract(new, True))
# ★Sovereign 0003: --s819 <cvt.cl as on the phone 21.10> - its q5_0 kernels under the phone compiler's narrowed
# arithmetic shift must reproduce the phone's live pattern (sj-cvt-check.cpp, namespace ash)
defs = ''
if a.s819:
    s819 = open(a.s819, encoding='utf-8').read().replace('\r\n', '\n')
    head = s819[s819.index('// ★Sovereign S16.819 ---'):s819.index('kernel void kernel_convert_block_q4_0_trans4_ns(')]
    body = span(s819, 'kernel_convert_block_q5_0_trans4_ns') + '\n\n' + span(s819, 'kernel_restore_block_q5_0_trans4_ns')
    open(os.path.join(a.out, 's819_q5_0.inc'), 'w', encoding='utf-8', newline='\n').write(head + '\n' + body + '\n')
    defs = ' /DSJ_HAVE_S819'
cpp = os.path.join(here, 'sj-cvt-check.cpp')
exe = os.path.join(a.out, 'sj-cvt-check.exe')
vcvars = r'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
cmd = 'call "%s" >nul && cl /nologo /std:c++17 /O2 /EHsc /utf-8%s /I"%s" "%s" /Fe:"%s" /Fo:"%s\\\\"' % (vcvars, defs, a.out, cpp, exe, a.out)
r = subprocess.run(cmd, shell=True, cwd=a.out)
if r.returncode != 0 or not os.path.exists(exe):
    raise SystemExit('compile failed')
sys.exit(subprocess.run([exe]).returncode)
