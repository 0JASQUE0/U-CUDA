"""VS 2026 compiler for trusted native KRS and adaptive solver sources.

This module executes native C++ and is not an expression sandbox. The same
MPFR headers/import library as the precision worker are used in each DLL.
"""
import ctypes as C
import functools
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import gmpy2 as g


@functools.cache
def _compiler():
    # CreateProcess resolves unqualified executables using the *parent* PATH,
    # even with env=..., so resolve cl inside the selected toolset explicitly.
    flags = subprocess.CREATE_NO_WINDOW
    if (os.environ.get("VisualStudioVersion") == "18.0" and
            os.environ.get("VSCMD_ARG_TGT_ARCH") == "x64" and os.environ.get("VCToolsInstallDir")):
        cl = Path(os.environ["VCToolsInstallDir"]) / "bin/Hostx64/x64/cl.exe"
        if cl.is_file():
            return cl, dict(os.environ)
    if "VS26" in os.environ:
        vcvars = Path(os.environ["VS26"])
    else:
        vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
        base = subprocess.check_output(
            [vswhere, "-latest", "-products", "*", "-version", "[18.0,19.0)",
             "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
             "-property", "installationPath", "-utf8"], creationflags=flags).decode("utf-8").strip()
        vcvars = Path(base) / "VC/Auxiliary/Build/vcvars64.bat"
    if not vcvars.is_file():
        raise RuntimeError("Visual Studio 2026 with MSVC x64 is required to compile KRS")
    cmd = f'cmd.exe /d /u /c "call "{vcvars}" >nul && set"'
    result = subprocess.run(cmd, capture_output=True, creationflags=flags, check=True)
    env = dict(line.split("=", 1) for line in result.stdout.decode("utf-16le").splitlines()
               if "=" in line and not line.startswith("="))
    if env.get("VisualStudioVersion") != "18.0" or env.get("VSCMD_ARG_TGT_ARCH") != "x64":
        raise RuntimeError("KRS requires the VS 2026 x64 environment")
    cl = Path(env["VCToolsInstallDir"]) / "bin/Hostx64/x64/cl.exe"
    return cl, env


def _inputs():
    here = Path(__file__).resolve().parent
    if getattr(sys, "frozen", False):
        site = Path(sys._MEIPASS)
        src = kernels = site / "kernels"
    else:
        site = Path(g.__file__).resolve().parents[1]
        src = here.parents[1] / "libs/domain/include/ucuda/domain"
        kernels = here.parents[1] / "resources/kernels"
    return (here / "compiled_numb.hpp", src / "configCUDA.h", kernels / "ucuda_adaptive.cuh",
            kernels / "ucuda_bdf.cuh", site / "gmpy2", site / "gmpy2.libs/mpfr.lib")


# Tokenize before replacing literals: strings, comments, array indices, bit
# masks, line directives and names such as k2e1 must be preserved verbatim.
_TOKEN = re.compile(r'''//[^\n]*|/\*[\s\S]*?\*/|R"(?P<tag>\w*)\([\s\S]*?\)(?P=tag)"|'''
                    r''' "(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|'''
                    r'''(?P<real>
                        0[xX](?:[\da-fA-F']+\.?[\da-fA-F']*|\.[\da-fA-F']+)[pP][+-]?[\d']+
                        |(?:\d[\d']*\.[\d']*|\.\d[\d']*)(?:[eE][+-]?[\d']+)?
                        |\d[\d']*[eE][+-]?[\d']+
                    )[fFlL]? | 0[xX][\da-fA-F']+[uUlL]* | (?P<integer>\d[\d']*[uUlL]*) |
                    (?P<name>long\s+double\b|(?:std::)?[a-zA-Z_]\w*)''', re.X)
_MATH = set(("abs acos acosh asin asinh atan atan2 atanh cbrt ceil copysign cos cosh erf erfc "
             "exp exp2 exp10 expm1 fabs fdim floor fma fmax fmin fmod frexp hypot isfinite isinf "
             "isnan ldexp lgamma log log10 log1p log2 max min nextafter pow remainder rint round "
             "signbit sin sinh sqrt tan tanh tgamma trunc").split())


def _rewrite(source, literals):
    def token(m):
        if m["real"]:
            value = m["real"].replace("'", "")
            return f"ucuda_lit[{literals.setdefault(value, len(literals))}]"
        if m["integer"]:
            value = m["integer"].replace("'", "")
            # Unsuffixed decimal integers beyond int64 cannot be parsed by
            # MSVC. Keep ordinary integers as indices and loop bounds.
            if (value.isdecimal() and not value.startswith("0") and
                    (len(value), value) > (19, "9223372036854775807")):
                return f"ucuda_lit[{literals.setdefault(value, len(literals))}]"
        name = m["name"]
        if name:
            if name in ("float", "double") or name.startswith("long "):
                return "numb"
            if not re.match(r"\s*\(", source[m.end():m.end()+32]):
                return name
            f = name.removeprefix("std::")
            if f in _MATH:
                return f
            if f.endswith("f") and f[:-1] in _MATH and f not in ("minf", "maxf"):
                return f[:-1]
        return m[0]
    source = _TOKEN.sub(token, source)
    source = re.sub(r"\bconstexpr\s+numb\b", "const numb", source)
    return re.sub(r"\bsizeof\s*\(\s*numb\s*\)\s*==\s*4\b", "(KRS_BITS == 32)", source)


def _function(source, name, statement):
    # Replace the binary64 bit manipulations, preserving the public signature.
    pattern = rf"(\b{name}\([^\n]*\)\s*\{{).*?^\}}"
    source, n = re.subn(pattern, lambda m: m[1] + "\n    " + statement + "\n}",
                        source, flags=re.M | re.S)
    if n != 1:
        raise RuntimeError(f"Unexpected kernel header for {name}")
    return source


def _config(source):
    source = re.sub(r"^template <>[^\n]*ucuda_node_fma<float>.*", "", source, flags=re.M)
    source = _function(source, "ucuda_log10_det", "return log10(x);")
    source = _function(source, "ucuda_exp10_det", "return exp10(y);")
    # The original constants in the complex functions contain only 20 digits.
    return (source.replace("(numb)2.30258509299404568402", "log(numb(10))")
            .replace("(numb)0.69314718055994530942", "log(numb(2))")
            .replace("1.57079632679489661923", "pi / 2"))


def _adaptive(source, dim, literals, lyapunov):
    # Use the core's exact controller branches. Its fast log/exp helpers and
    # h_min calculation reinterpret binary64 bits, so use MPFR directly here.
    source = _function(source, "ucuda_ctl_log2", "return log2(x);")
    source = _function(source, "ucuda_ctl_exp2", "return exp2(y);")
    source = _function(source, "ucuda_ad_hmin_auto",
                       "const numb u = 10 * fabs(nextafter(t, INFINITY) - t);\n"
                       "    return max(u, span > 0 ? (numb)1e-12 * span : (numb)0);")
    source = re.sub(r"#define UCUDA_AD_MAXN\s+\d+", f"#define UCUDA_AD_MAXN {max(32, dim)}", source)
    source = re.sub(r"#define UCUDA_AD_BIG .*", "#define UCUDA_AD_BIG krs_big", source)
    source = re.sub(r"#define UCUDA_AD_DAE_EPS .*", "#define UCUDA_AD_DAE_EPS UCUDA_NUMB_EPS", source)
    source = re.sub(r"#define UCUDA_NUMB_EPS .*", "", source)
    if lyapunov:
        # A DAE with n coordinates and NC<n differential variables has
        # NC vectors of length n. The GPU helper assumes a square frame.
        i = source.index("inline void ucuda_lyap_gs(")
        j = source.index("\n}", i)
        gs = source[i:j].replace("int n, numb* den", "int n, numb* den, int count")
        if gs.count("i < n;") != 2:
            raise RuntimeError("Unexpected Gram-Schmidt implementation in ucuda_adaptive.cuh")
        source = source[:i] + gs.replace("i < n;", "i < count;") + source[j:]
        source = source.replace("ucuda_lyap_gs(z, y, n, nullptr);", "ucuda_lyap_gs(z, y, n, nullptr, NC);")
        source = source.replace("ucuda_lyap_gs(y, z, n, den);", "ucuda_lyap_gs(y, z, n, den, NC);")
    # The same exact 24-bit seed must initialize all four Lyapunov modes.
    rng = re.search(r"UCUDA_HD inline float ucuda_lyap_rng_uniform\(.*?^\}", source, re.S | re.M)
    return (_rewrite(source[:rng.start()], literals) + rng[0] +
            _rewrite(source[rng.end():], literals))


def _bdf(source, bits, lyapunov):
    source = source.replace("S.BP.hmin = 0;", "S.BP.hmin = P.hmin;")
    if lyapunov:
        # A fresh clone and a base trajectory that retains multistep history
        # accumulate different truncation errors even as eps tends to zero.
        # Start both histories at each block boundary with identical settings.
        marker = "while (S.t < tb && !S.diverged)"
        source = source.replace(marker,
            "ucuda_bdf_start(S.C, fn, n, UCUDA_BDF_NX, S.kidx, S.X, S.atol, S.BP, "
            "tStart, NT, 1, S.ws, S.bst);\n        " + marker)
        source = source.replace("for (int i = 0; i < n; ++i) yc[i] = UCUDA_BDF_V(cl.ws, n, 2)[i];",
                                "ucuda_bdf_interp(cl.C, cl.ws, cl.C.t, yc, nullptr);")
    if bits == 32:
        # A Newton correction can be too small to change *any* binary32
        # component while exceeding the double-oriented WRMS tolerance.
        source = source.replace(
            "for (int i = 0; i < N; ++i) y[i] += R[i];",
            """bool unchanged = true;
            for (int i = 0; i < N; ++i) {
                const numb prev = y[i];
                y[i] += R[i];
                if (y[i] != prev) unchanged = false;
            }
            if (unchanged && ucuda_bdf_finite(y, N)) { conv = true; break; }""")
    return source


_SERIES = r"""
extern "C" UC_EXPORT int krs_series(const char** input, int param_count,
        long long start, int count, int stride, char* out) {
    precision_scope guard;
    std::vector<numb> X(AMOUNTOFX), a(param_count);
    for (auto& x : X) x = from_text(*input++);
    for (auto& p : a) p = from_text(*input++);
    const numb h = from_text(input[0]), t = from_text(input[1]), maximum = from_text(input[2]);
    const bool bounded = maximum > 0;
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < stride; ++j, ++start) {
            fixed_step(X.data(), a.data(), h, start == 0 ? t : t + start * h);
            for (const auto& x : X)
                if (!isfinite(x) || (bounded && fabs(x) > maximum)) return -1;
        }
        for (const auto& x : X) { to_text(x, out); out += 128; }
    }
    return 0;
}
"""


def _sources(bits, dim, body, extra_source):
    scalar, config, adaptive, bdf, _, _ = _inputs()
    literals = {}
    headers = {"compiled_numb.hpp": scalar.read_text("utf-8"),
               "configCUDA.h": _rewrite(_config(config.read_text("utf-8-sig")), literals)}
    if "ucuda_adaptive.cuh" in extra_source or "ucuda_bdf.cuh" in extra_source:
        lyapunov = "UCUDA_AD_LYAPUNOV" in extra_source
        headers["ucuda_adaptive.cuh"] = _adaptive(adaptive.read_text("utf-8-sig"), dim, literals, lyapunov)
        bdf_text = bdf.read_text("utf-8-sig").replace("2.220446049250313e-16", "UCUDA_NUMB_EPS")
        if "UCUDA_BDF_DRIVER" in extra_source or "ucuda_bdf.cuh" in extra_source:
            bdf_text = _bdf(bdf_text, bits, lyapunov)
        headers["ucuda_bdf.cuh"] = _rewrite(bdf_text.replace("(numb)1e300", "krs_big"), literals)
    body = _rewrite(body, literals)
    extra_source = _rewrite(extra_source, literals)
    ctx = g.ieee(bits)
    digits = {32: 9, 64: 17, 128: 36, 256: 73}[bits]
    constants = ",\n".join(f'literal("{s}")' for s in literals)
    headers["step.cpp"] = f"""
#define KRS_BITS {bits}
#define KRS_PREC {ctx.precision}
#define KRS_DIGITS {digits}
#define KRS_EMIN ({ctx.emin})
#define KRS_EMAX {ctx.emax}
#define AMOUNTOFX {dim}
#include "compiled_numb.hpp"
namespace krs {{
static numb literal(const char* s) {{ precision_scope guard; return from_text(s); }}
static const numb krs_big = literal("1e{ {32:38,64:300,128:4900,256:78900}[bits] }");
static const numb ucuda_lit[] = {{ {constants} }};
#include "configCUDA.h"
static void fixed_step(numb* X, const numb* a, numb h, numb ucuda_t) {{
#line 1 "krs"
{body}
}}
#line 1 "integration"
{_SERIES}
#line 1 "adaptive"
{extra_source}
}}
"""
    return headers


@functools.cache
def _tool_id():
    cl, _ = _compiler()
    *_, inc, lib = _inputs()
    digest = hashlib.sha256(f"{cl.name}:{cl.stat().st_mtime_ns}:{g.mpfr_version()}".encode())
    for file in (inc / "gmp.h", inc / "mpfr.h", lib):
        digest.update(file.read_bytes())
    return digest.digest()


def _compile(sources):
    cl, env = _compiler()
    *_, inc, lib = _inputs()
    key = hashlib.sha256(_tool_id())
    for name, value in sources.items():
        key.update(name.encode() + b"\0" + value.encode("utf-8") + b"\0")
    cache = Path(os.environ["LOCALAPPDATA"]) / "U-CUDA/precision"
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"{key.hexdigest()}.dll"
    if not target.is_file():
        with tempfile.TemporaryDirectory(dir=cache) as work:
            for name, value in sources.items():
                (Path(work) / name).write_text(value, encoding="utf-8")
            cmd = [cl, "/nologo", "/utf-8", "/EHsc", "/std:c++17", "/fp:strict",
                   "/O2", "/MD", "/LD", "/bigobj", f"/I{inc}", "step.cpp", lib]
            result = subprocess.run(cmd, cwd=work, env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
            if result.returncode:
                try:
                    log = result.stdout.decode("utf-8")
                except UnicodeDecodeError:
                    log = result.stdout.decode("oem", errors="replace")
                raise RuntimeError("KRS compilation failed\n" + log[:6000])
            try:
                (Path(work) / "step.dll").rename(target)
            except FileExistsError:
                pass  # Another worker finished the same source first.
    return C.CDLL(str(target))


class CompiledStep:
    """Trusted C++ fixed step plus optional additional exported C functions."""

    def __init__(self, bits, dim, body, extra_source=""):
        if bits not in (32, 64, 128, 256) or type(dim) is not int or dim < 1:
            raise ValueError("Invalid KRS precision or dimension")
        self.bits, self.dim = bits, dim
        self.lib = _compile(_sources(bits, dim, body, extra_source))
        self.lib.krs_series.argtypes = [C.POINTER(C.c_char_p), C.c_int, C.c_longlong,
                                       C.c_int, C.c_int, C.c_char_p]
        self.lib.krs_series.restype = C.c_int

    def step(self, state, params, h, t, *, maximum=0):
        return self.series(state, params, h, t, 1, maximum=maximum)[0]

    def series(self, state, params, h, t, steps, stride=1, *, maximum=0, offset=0):
        """Return states after stride, 2*stride, ... integration steps."""
        if len(state) != self.dim:
            raise ValueError("KRS state dimension does not match the compiled step")
        if not (0 < stride <= 2147483647 and 0 <= steps and 0 <= offset < 2**63 - steps
                and steps % stride == 0):
            raise ValueError("KRS step count must be a non-negative multiple of stride")
        result = []
        chunk = max(1, 32768 // self.dim)
        with g.ieee(self.bits):
            for first in range(0, steps // stride, chunk):
                n = min(chunk, steps // stride - first)
                out = C.create_string_buffer(128 * self.dim * n)
                fields = [str(x).encode("ascii") for x in (*state, *params, h, t, maximum)]
                inputs = (C.c_char_p * len(fields))(*fields)
                if self.lib.krs_series(inputs, len(params), offset + first * stride, n, stride, out):
                    raise ArithmeticError("KRS integration diverged or exceeded the maximum")
                for pos in range(0, len(out), 128 * self.dim):
                    state = tuple(g.mpfr(out[i:i + 128].split(b"\0", 1)[0])
                                  for i in range(pos, pos + self.dim * 128, 128))
                    result.append(state)
        return result
