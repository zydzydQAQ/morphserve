// Copyright 2026 Crossfade Authors.

#include "cuda_driver.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <dlfcn.h>

namespace crossfade::runtime {

namespace {

template <typename Fn>
Status LoadSym(void* lib, Fn& out, const char* primary,
               const char* fallback = nullptr) {
  void* sym = dlsym(lib, primary);
  if (!sym && fallback) sym = dlsym(lib, fallback);
  if (!sym) {
    return Status::Runtime(std::string("missing CUDA driver symbol: ") +
                           primary);
  }
  static_assert(sizeof(Fn) == sizeof(void*),
                "POSIX dlsym requires function pointer size == void*");
  std::memcpy(&out, &sym, sizeof(out));
  return Status::Ok();
}

}  // namespace

Status CudaDriver::Init() {
  lib_ = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
  if (!lib_) lib_ = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
  if (!lib_) {
    const char* err = dlerror();
    return Status::Runtime(std::string("dlopen libcuda.so.1 failed: ") +
                           (err ? err : "unknown"));
  }
  Status st;
#define CF_LOAD(field, name)              \
  do {                                    \
    st = LoadSym(lib_, field, name);      \
    if (!st.ok()) return st;              \
  } while (0)
#define CF_LOAD2(field, primary, fallback)            \
  do {                                                \
    st = LoadSym(lib_, field, primary, fallback);     \
    if (!st.ok()) return st;                          \
  } while (0)
  CF_LOAD(cuInit, "cuInit");
  CF_LOAD(cuGetErrorName, "cuGetErrorName");
  CF_LOAD(cuGetErrorString, "cuGetErrorString");
  CF_LOAD(cuDeviceGetCount, "cuDeviceGetCount");
  CF_LOAD(cuDeviceGet, "cuDeviceGet");
  CF_LOAD(cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
  CF_LOAD2(cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2",
           "cuDevicePrimaryCtxRelease");
  CF_LOAD(cuCtxSetCurrent, "cuCtxSetCurrent");
  CF_LOAD(cuCtxGetCurrent, "cuCtxGetCurrent");
  CF_LOAD(cuCtxGetDevice, "cuCtxGetDevice");
  CF_LOAD(cuCtxSynchronize, "cuCtxSynchronize");
  CF_LOAD2(cuMemGetInfo, "cuMemGetInfo_v2", "cuMemGetInfo");
  CF_LOAD(cuMemGetAllocationGranularity, "cuMemGetAllocationGranularity");
  CF_LOAD(cuMemCreate, "cuMemCreate");
  CF_LOAD(cuMemRelease, "cuMemRelease");
  CF_LOAD(cuMemAddressReserve, "cuMemAddressReserve");
  CF_LOAD(cuMemAddressFree, "cuMemAddressFree");
  CF_LOAD(cuMemMap, "cuMemMap");
  CF_LOAD(cuMemUnmap, "cuMemUnmap");
  CF_LOAD(cuMemSetAccess, "cuMemSetAccess");
  CF_LOAD(cuMemHostAlloc, "cuMemHostAlloc");
  CF_LOAD(cuMemFreeHost, "cuMemFreeHost");
  CF_LOAD2(cuMemHostRegister, "cuMemHostRegister_v2", "cuMemHostRegister");
  CF_LOAD(cuMemHostUnregister, "cuMemHostUnregister");
  CF_LOAD2(cuMemcpyHtoD, "cuMemcpyHtoD_v2", "cuMemcpyHtoD");
  CF_LOAD2(cuMemcpyDtoH, "cuMemcpyDtoH_v2", "cuMemcpyDtoH");
  CF_LOAD2(cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync");
  CF_LOAD2(cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync");
  CF_LOAD(cuCtxGetStreamPriorityRange, "cuCtxGetStreamPriorityRange");
  CF_LOAD(cuStreamCreate, "cuStreamCreate");
  CF_LOAD(cuStreamCreateWithPriority, "cuStreamCreateWithPriority");
  CF_LOAD2(cuStreamDestroy, "cuStreamDestroy_v2", "cuStreamDestroy");
  CF_LOAD(cuStreamSynchronize, "cuStreamSynchronize");
  CF_LOAD(cuStreamWaitEvent, "cuStreamWaitEvent");
  CF_LOAD(cuEventCreate, "cuEventCreate");
  CF_LOAD2(cuEventDestroy, "cuEventDestroy_v2", "cuEventDestroy");
  CF_LOAD(cuEventRecord, "cuEventRecord");
  CF_LOAD(cuEventSynchronize, "cuEventSynchronize");
#undef CF_LOAD
#undef CF_LOAD2
  return Status::Ok();
}

CudaDriver* CudaDriver::Get(Status* out_status) noexcept {
  static std::once_flag once;
  static CudaDriver drv;
  std::call_once(once, [&]() { drv.init_status_ = drv.Init(); });
  if (out_status) *out_status = drv.init_status_;
  return drv.init_status_.ok() ? &drv : nullptr;
}

bool CudaDriver::IsAvailable() noexcept {
  CudaDriver* drv = Get();
  if (!drv || drv->cuInit(0) != CUDA_SUCCESS) return false;
  int cnt = 0;
  return drv->cuDeviceGetCount(&cnt) == CUDA_SUCCESS && cnt > 0;
}

std::string CudaDriver::ErrStr(CUresult res) const {
  const char* name = nullptr;
  const char* desc = nullptr;
  if (cuGetErrorName) cuGetErrorName(res, &name);
  if (cuGetErrorString) cuGetErrorString(res, &desc);
  return std::string(name ? name : ("CUresult(" + std::to_string(res) + ")")) +
         ": " + (desc ? desc : "unknown");
}

Status CudaDriver::Check(CUresult res, const char* what) const {
  if (res == CUDA_SUCCESS) return Status::Ok();
  const std::string msg = std::string(what) + " failed: " + ErrStr(res);
  return (res == CUDA_ERROR_OUT_OF_MEMORY) ? Status::Oom(msg)
                                           : Status::Runtime(msg);
}

Status CudaDriver::MemcpyHtoD(int device, uint64_t dst_va, const void* src_host,
                              size_t nbytes) const {
  if (nbytes == 0) return Status::Ok();
  if (!dst_va || !src_host) return Status::InvalidArg("null HtoD pointer");
  Status st = Check(cuInit(0), "cuInit");
  if (!st.ok()) return st;
  CUdevice dev = 0;
  st = Check(cuDeviceGet(&dev, device), "cuDeviceGet");
  if (!st.ok()) return st;
  CUcontext ctx = nullptr;
  st = Check(cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain");
  if (!st.ok()) return st;
  CUcontext prev = nullptr;
  const bool got_prev = (cuCtxGetCurrent(&prev) == CUDA_SUCCESS);
  st = Check(cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
  if (st.ok()) {
    st = Check(cuMemcpyHtoD(static_cast<CUdeviceptr>(dst_va), src_host, nbytes),
               "cuMemcpyHtoD");
  }
  if (got_prev) cuCtxSetCurrent(prev);
  cuDevicePrimaryCtxRelease(dev);
  return st;
}

Status CudaDriver::MemcpyDtoH(int device, void* dst_host, uint64_t src_va,
                              size_t nbytes) const {
  if (nbytes == 0) return Status::Ok();
  if (!dst_host || !src_va) return Status::InvalidArg("null DtoH pointer");
  Status st = Check(cuInit(0), "cuInit");
  if (!st.ok()) return st;
  CUdevice dev = 0;
  st = Check(cuDeviceGet(&dev, device), "cuDeviceGet");
  if (!st.ok()) return st;
  CUcontext ctx = nullptr;
  st = Check(cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain");
  if (!st.ok()) return st;
  CUcontext prev = nullptr;
  const bool got_prev = (cuCtxGetCurrent(&prev) == CUDA_SUCCESS);
  st = Check(cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
  if (st.ok()) {
    st = Check(cuMemcpyDtoH(dst_host, static_cast<CUdeviceptr>(src_va), nbytes),
               "cuMemcpyDtoH");
  }
  if (got_prev) cuCtxSetCurrent(prev);
  cuDevicePrimaryCtxRelease(dev);
  return st;
}

// ==================== HostCudaPinner ====================

HostCudaPinner& HostCudaPinner::Instance() {
  static HostCudaPinner pinner;
  return pinner;
}

Status HostCudaPinner::EnsureCtxLocked(CudaDriver* drv, int device) {
  Status st = drv->Check(drv->cuInit(0), "cuInit");
  if (!st.ok()) return st;
  CUcontext cur = nullptr;
  st = drv->Check(drv->cuCtxGetCurrent(&cur), "cuCtxGetCurrent");
  if (!st.ok()) return st;
  if (cur) return Status::Ok();
  if (!retained_ctx_) {
    CUdevice dev = 0;
    st = drv->Check(drv->cuDeviceGet(&dev, device >= 0 ? device : 0),
                    "cuDeviceGet");
    if (!st.ok()) return st;
    st = drv->Check(drv->cuDevicePrimaryCtxRetain(&retained_ctx_, dev),
                    "cuDevicePrimaryCtxRetain");
    if (!st.ok()) return st;
    retained_dev_ = dev;
  }
  return drv->Check(drv->cuCtxSetCurrent(retained_ctx_), "cuCtxSetCurrent");
}

void HostCudaPinner::ReleaseCtxIfIdleLocked(CudaDriver* drv) noexcept {
  if (pinned_.empty() && retained_ctx_) {
    CUcontext cur = nullptr;
    if (drv->cuCtxGetCurrent(&cur) == CUDA_SUCCESS && cur == retained_ctx_) {
      drv->cuCtxSetCurrent(nullptr);
    }
    drv->cuDevicePrimaryCtxRelease(retained_dev_);
    retained_ctx_ = nullptr;
  }
}

Status HostCudaPinner::RegisterHost(void* ptr, size_t nbytes, int device) {
  if (!ptr || nbytes == 0) return Status::InvalidArg("invalid host pin buffer");
  Status st;
  CudaDriver* drv = CudaDriver::Get(&st);
  if (!drv) return st;
  std::lock_guard<std::mutex> lock(mu_);
  st = EnsureCtxLocked(drv, device);
  if (!st.ok()) return st;
  st = drv->Check(drv->cuMemHostRegister(ptr, nbytes, CU_MEMHOSTREGISTER_PORTABLE),
                  "cuMemHostRegister");
  if (!st.ok()) {
    ReleaseCtxIfIdleLocked(drv);
    return st;
  }
  pinned_.insert(ptr);
  return Status::Ok();
}

Status HostCudaPinner::UnregisterHost(void* ptr) noexcept {
  if (!ptr) return Status::InvalidArg("null unpin pointer");
  CudaDriver* drv = CudaDriver::Get();
  if (!drv) return Status::Runtime("CUDA driver unavailable");
  std::lock_guard<std::mutex> lock(mu_);
  CUcontext cur = nullptr;
  if (drv->cuCtxGetCurrent(&cur) == CUDA_SUCCESS && !cur && retained_ctx_) {
    drv->cuCtxSetCurrent(retained_ctx_);
  }
  const CUresult rc = drv->cuMemHostUnregister(ptr);
  if (pinned_.erase(ptr) > 0) ReleaseCtxIfIdleLocked(drv);
  return drv->Check(rc, "cuMemHostUnregister");
}

Status HostCudaPinner::StreamH2dChunksGbps(uint64_t dst_dev_ptr,
                                           const void* src_host, size_t nbytes,
                                           size_t chunk_bytes,
                                           void* cuda_stream,
                                           double* out_gbps) {
  if (!out_gbps) return Status::InvalidArg("null out_gbps");
  if (nbytes == 0) {
    *out_gbps = 0.0;
    return Status::Ok();
  }
  Status st;
  CudaDriver* drv = CudaDriver::Get(&st);
  if (!drv) return st;
  CUcontext cur_ctx = nullptr;
  CUcontext retained_temp = nullptr;
  CUdevice temp_dev = 0;
  if (drv->cuCtxGetCurrent(&cur_ctx) != CUDA_SUCCESS || !cur_ctx) {
    std::lock_guard<std::mutex> lk(mu_);
    if (retained_ctx_) {
      st = drv->Check(drv->cuCtxSetCurrent(retained_ctx_), "stream_h2d set retained ctx");
      if (!st.ok()) return st;
    } else if (drv->cuInit(0) == CUDA_SUCCESS &&
               drv->cuDeviceGet(&temp_dev, 0) == CUDA_SUCCESS &&
               drv->cuDevicePrimaryCtxRetain(&retained_temp, temp_dev) == CUDA_SUCCESS) {
      st = drv->Check(drv->cuCtxSetCurrent(retained_temp), "stream_h2d set temp ctx");
      if (!st.ok()) {
        drv->cuDevicePrimaryCtxRelease(temp_dev);
        return st;
      }
    }
  }
  struct TempCtxGuard {
    CudaDriver* drv;
    CUdevice dev;
    CUcontext retained;
    ~TempCtxGuard() noexcept {
      if (retained) {
        drv->cuCtxSetCurrent(nullptr);
        drv->cuDevicePrimaryCtxRelease(dev);
      }
    }
  } temp_guard{drv, temp_dev, retained_temp};
  CUstream stream = reinterpret_cast<CUstream>(cuda_stream);
  st = drv->Check(drv->cuStreamSynchronize(stream), "pre-stream_h2d sync");
  if (!st.ok()) return st;
  const size_t eff_chunk = std::max<size_t>(4096, chunk_bytes);
  const auto t0 = std::chrono::steady_clock::now();
  const auto* src = static_cast<const uint8_t*>(src_host);
  for (size_t off = 0; off < nbytes; off += eff_chunk) {
    const size_t sz = std::min(eff_chunk, nbytes - off);
    st = drv->Check(
        drv->cuMemcpyHtoDAsync(static_cast<CUdeviceptr>(dst_dev_ptr + off),
                               src + off, sz, stream),
        "cuMemcpyHtoDAsync");
    if (!st.ok()) return st;
  }
  st = drv->Check(drv->cuStreamSynchronize(stream), "post-stream_h2d sync");
  if (!st.ok()) return st;
  const double dt_s = std::max(
      1e-6,
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count());
  *out_gbps = (static_cast<double>(nbytes) / 1e9) / dt_s;
  return Status::Ok();
}

}  // namespace crossfade::runtime
