#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
using numb = double;
#include "../libs/cuda/src/device/lyapclass_math.cuh"

static void check(bool result) {
    if (!result) throw std::runtime_error("Ginelli or principal angle mismatch");
}

int main() {
    // M = [2 1; 0 0.5], Q=I. Eigenvectors (1,0) and (-2,3).
    const numb r[] = {2,1,.5};
    numb c[4], theta[2];
    lyapclass::seed<2>(c);
    for (int k=0; k<32; ++k) check(lyapclass::backward<2>(r,c));
    check(c[0]==1 && c[1]==0);
    check(std::abs(c[2]+2/std::sqrt(13.))<1e-13 && std::abs(c[3]-3/std::sqrt(13.))<1e-13);
    check(lyapclass::angles<2>(c,theta));
    check(std::abs(theta[1]-std::atan(1.5))<1e-13);
    const numb singular[] = {1,0,0};
    check(!lyapclass::backward<2>(singular,c));

    // The projected trailing plane has singular values sqrt(2/3) and zero.
    numb v[] = {1,0,0,0, 0,1,0,0, 1,1,1,0, 0,0,0,1}, a[4];
    check(lyapclass::angles<4>(v,a));
    check(std::abs(a[2]-std::acos(std::sqrt(2./3)))<1e-13);
    // Scaled norm: components 1e-170 and 1e+170 normalize without under- or overflow.
    numb tiny[] = {3e-170, 4e-170}, huge[] = {3e170, 4e170}, zero2[] = {0, 0};
    check(lyapclass::normalize(tiny,2) && std::abs(tiny[0]-.6)<1e-15 && std::abs(tiny[1]-.8)<1e-15);
    check(lyapclass::normalize(huge,2) && std::abs(huge[0]-.6)<1e-15 && std::abs(huge[1]-.8)<1e-15);
    check(!lyapclass::normalize(zero2,2));

    // Rank-deficient tail (c3 = c2): the angle at p=1 is unknown, never reported as zero.
    numb deg[] = {1,0,0, 0,1,0, 0,1,0}, t3[3];
    check(!lyapclass::angles<3>(deg,t3));
    // A tail that is only nearly degenerate but well resolved keeps the exact angle pi/2.
    numb near[] = {1,0,0, 0,1,0, 0,1,1e-6}, n3[3];
    check(lyapclass::angles<3>(near,n3) && std::abs(n3[1]-std::acos(0.))<1e-12);

    lyapclass::seed<2>(c);
    auto start = std::chrono::steady_clock::now();
    for (int k=0; k<100000; ++k) check(lyapclass::backward<2>(r,c));
    std::cout << "100k backward steps (ms): "
              << std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()
              << " checksum " << c[2] << '\n';
}
