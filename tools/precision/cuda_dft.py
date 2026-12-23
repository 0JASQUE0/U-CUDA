"""Regular-grid DFT with one CUDA lane per independent Fourier sum."""
import ctypes as C
import gmpy2 as g

from cuda_runtime import Module
from cuda_step import _sources, _read
from runner import encoded, decoded


def spectra(pb, signals):
    bits, nf = pb.bits, pb.nfreq
    width = bits//8
    source, headers = _sources(bits,1,"","")
    module = Module(bits,source+"\n"+_read("cuda_dft.cuh"),headers,False,True,entry=b"wide_dft")
    angles = [2*g.const_pi()*(pb.a["h"]*pb.stride)*freq for freq in pb.frequencies]
    matrix = []
    while len(matrix)<pb.n:
        values = next(signals)
        n = len(values)
        # Bound both the phase table and the number of simultaneous outputs.
        if not matrix:
            table = bytearray()
            for k in range(0,n,1000):
                pb._check()
                for angle in angles:
                    s,c = g.sin_cos(angle*k if k else angle)
                    table.extend(encoded(s,bits))
                    table.extend(encoded(c,bits))
        count = min(pb.n-len(matrix),max(1,(32<<20)//(width*(n+4*nf))))
        data = bytearray(table)
        for i in range(count):
            signal = next(signals) if i else values
            if len(signal)!=n:
                raise ValueError("Inconsistent DFT sample count")
            for x in signal:
                data.extend(encoded(x,bits))
        args = [C.c_int(nf), C.c_int(n)]
        _,raw,_,_ = module.run(bytes(data),args,count*nf,4*count*nf*width,0,pb._check,
                               steps=n,budget=128,pulse=lambda ms,_:pb.ms.append(ms))
        pb.hash.update(raw)
        for i in range(count):
            row = []
            for j in range(nf):
                offset = 4*(i*nf+j)*width
                real = decoded(raw[offset:offset+width],bits,allow_nonfinite=True)
                imag = decoded(raw[offset+width:offset+2*width],bits,allow_nonfinite=True)
                row.append((real/n,imag/n))
            matrix.append(row)
    return matrix
