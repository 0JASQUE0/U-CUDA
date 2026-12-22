// One lane per (signal, frequency). Preserve serial summation and restart
// the phase from correctly rounded MPFR values every thousand samples.
extern "C" __global__ void wide_dft(const numb* data, int nf, int samples,
        int begin, int end, numb* out, int* status, int lanes) {
    const int lane=blockDim.x*blockIdx.x+threadIdx.x;
    if(lane>=lanes) return;
    const int f=lane%nf;
    const numb *y=data+2*nf*(1+(samples-1)/1000)+(lane/nf)*samples;
    const numb ds=data[2*f], dc=data[2*f+1];
    out+=4*lane;
    numb real{}, imag{}, s{}, c(1);
    if(begin) { real=out[0]; imag=out[1]; s=out[2]; c=out[3]; }
    for(int k=begin;k<end;++k) {
        if(k && k%1000==0) {
            int pos=2*((k/1000)*nf+f);
            s=data[pos]; c=data[pos+1];
        }
        real+=y[k]*c;
        imag+=y[k]*s;
        const numb next=c*dc-s*ds;
        s=s*dc+c*ds;
        c=next;
    }
    out[0]=real; out[1]=imag; out[2]=s; out[3]=c;
    status[lane]=end;
}
