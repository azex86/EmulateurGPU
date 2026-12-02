/* gpuemu — cuSOLVER dense (types) */
#ifndef __GPUEMU_CUSOLVERDN_H__
#define __GPUEMU_CUSOLVERDN_H__
#include "cuda_runtime_api.h"
#include "cublas_api.h"
#include "cusolver_common.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct cusolverDnContext* cusolverDnHandle_t;
cusolverStatus_t cusolverDnCreate(cusolverDnHandle_t* handle);
cusolverStatus_t cusolverDnDestroy(cusolverDnHandle_t handle);
cusolverStatus_t cusolverDnSetStream(cusolverDnHandle_t handle, cudaStream_t streamId);
#ifdef __cplusplus
}
#endif
#endif
