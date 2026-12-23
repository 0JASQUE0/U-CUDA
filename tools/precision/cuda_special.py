"""Generate IEEE-rounded coefficients and the 2/pi digits used by NVRTC."""
from functools import cache
from pathlib import Path

import gmpy2 as g

from runner import encoded


def _coefficients(bits, name, values):
    words = []
    with g.ieee(bits) as ctx:
        for x in values:
            data = encoded(g.mpfr(x, ctx.precision), bits)
            limbs = (int.from_bytes(data[i:i+8], "little") for i in range(0, len(data), 8))
            words.append("{{" + ",".join(f"0x{v:016x}ULL" for v in limbs) + "}}")
    return f"__device__ const Raw {name}[] = {{\n" + ",\n".join(words) + "\n};\n"


def _two_over_pi(bits):
    # At exponent e, the reduction needs digits near e/24 and two more
    # significands for cancellation when the input is near a multiple of pi/2.
    ctx = g.ieee(bits)
    count = ctx.emax//24 + 2*((ctx.precision+23)//24) + 7
    with g.context(precision=24*count+128, subnormalize=False, emax=1073741823):
        value = g.mul_2exp(2/g.const_pi(), 24*count)
        digits = int(g.floor(value)).to_bytes(count*3, "big")
    words = [f"0x{digits[i:i+3].hex()}u" for i in range(0, len(digits), 3)]
    rows = [",".join(words[i:i+12]) for i in range(0, count, 12)]
    return "__device__ const unsigned krs_two_over_pi[] = {\n" + ",\n".join(rows) + "\n};\n"


@cache
def special_source(bits, trigonometric=True):
    """Return one translation-unit fragment after the scalar and log/exp helpers."""
    if bits not in (128, 256):
        raise ValueError("Special function tables require Quad or Octuple")
    quad = bits == 128
    parts = []
    if trigonometric:
        parts.append("#define KRS_REDUCE_ANGLE 1\n" + _two_over_pi(bits))
    # Extra working precision protects the recurrence for exp(x*x)*erfc(x)
    # and the subtraction of the leading terms of the zeta function.
    with g.context(precision=1024, subnormalize=False, emin=-1073741823, emax=1073741823):
        pi = g.const_pi()
        one = g.mpfr(1)

        def table(name, values):
            parts.append(_coefficients(bits, name, values))

        terms = 21 if quad else 33
        table("krs_sin_coeff", (one/g.fac(2*i+1) for i in range(terms)))
        table("krs_cos_coeff", (one/g.fac(2*i) for i in range(terms)))
        table("krs_atan_coeff", (one/(2*i+1) for i in range(21 if quad else 40)))
        table("krs_erf_coeff", (2/(g.sqrt(pi)*g.fac(i)*(2*i+1)) for i in range(39 if quad else 60)))

        # Maclaurin series in (5-x). Its terms are all positive on [1,5].
        erfcx = [g.exp(25)*g.erfc(5)]
        erfcx.append(2/g.sqrt(pi)-10*erfcx[0])
        for i in range(2, 128 if quad else 208):
            erfcx.append(2*(erfcx[-2]-5*erfcx[-1])/i)
        table("krs_erfcx_coeff", erfcx)

        # log Gamma(4+z) - log Gamma(4), divided by z. Removing the first
        # three terms of zeta(n) reduces the series ratio to at most 1/8.
        lg = [one*11/6-g.const_euler()]
        for n in range(2, 46 if quad else 88):
            lg.append((-1)**n*(g.zeta(n)-1-one/2**n-one/3**n)/n)
        table("krs_lg_coeff", lg)
        table("krs_stirling_coeff", (
            (-1)**(n+1)*2*g.zeta(2*n)*g.fac(2*n-2)/(2*pi)**(2*n)
            for n in range(1, 21 if quad else 41)))
    parts.append(Path(__file__).with_suffix(".cuh").read_text(encoding="utf-8"))
    return "\n".join(parts)
