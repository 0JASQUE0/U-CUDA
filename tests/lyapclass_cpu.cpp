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
    lyapclass::seed<2>(c);
    auto start = std::chrono::steady_clock::now();
    for (int k=0; k<100000; ++k) check(lyapclass::backward<2>(r,c));
    std::cout << "100k backward steps (ms): "
              << std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()
              << " checksum " << c[2] << '\n';
}
