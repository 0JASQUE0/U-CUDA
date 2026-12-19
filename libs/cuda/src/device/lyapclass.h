// Shared sizes in units of numb, for one trajectory.
namespace lyapclass {
#ifdef __CUDACC__
#define LC_SIZE __host__ __device__ constexpr
#else
#define LC_SIZE constexpr
#endif
LC_SIZE int frame_size(int n) { return n*n + n*(n+1)/2; }
LC_SIZE int row_size(int n) { return n*n + 3*n + 1; }
// Split indices start at one. Use the spare split-zero slot for flow statistics.
// failed: the CLV window broke down (degenerate R or vectors); the LS spectrum stays valid.
enum { speed_min = 0, speed_sum = 1, failed = 2 };
LC_SIZE int stats_size(int n) { return 6*n; }
#undef LC_SIZE
}
