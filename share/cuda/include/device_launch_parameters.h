/* gpuemu : variables intégrées (threadIdx...) fournies par clang */
#pragma once
#if defined(__CUDA__) && defined(__clang__)
#include "__clang_cuda_builtin_vars.h"
#endif
