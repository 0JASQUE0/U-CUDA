#include "ucuda/platform/platform_paths.h"

// Native KRS compilation resolves resources relative to the host executable.
std::string exe_dir() { return platform::executable_dir(); }
