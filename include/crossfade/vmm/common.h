// Copyright 2026 Crossfade Authors.
// Exception-free Status & POSIX dynamic symbol helper for the C++17 VMM runtime.

#ifndef CROSSFADE_VMM_COMMON_H_
#define CROSSFADE_VMM_COMMON_H_

#include <cstring>
#include <dlfcn.h>
#include <string>
#include <utility>

namespace crossfade::vmm {

enum class StatusCode : int {
  kOk = 0,
  kRuntime = 1,
  kOom = 2,
  kInvalidArg = 3,
};

class Status {
 public:
  Status() noexcept = default;
  Status(StatusCode code, std::string msg)
      : code_(code), message_(std::move(msg)) {}

  static Status Ok() noexcept { return Status{}; }
  static Status Runtime(std::string msg) {
    return Status(StatusCode::kRuntime, std::move(msg));
  }
  static Status Oom(std::string msg) {
    return Status(StatusCode::kOom, std::move(msg));
  }
  static Status InvalidArg(std::string msg) {
    return Status(StatusCode::kInvalidArg, std::move(msg));
  }

  bool ok() const noexcept { return code_ == StatusCode::kOk; }
  bool is_oom() const noexcept { return code_ == StatusCode::kOom; }
  StatusCode code() const noexcept { return code_; }
  const std::string& message() const noexcept { return message_; }

 private:
  StatusCode code_ = StatusCode::kOk;
  std::string message_;
};

template <typename Fn>
inline Fn LoadDlSym(void* handle, const char* primary,
                    const char* fallback = nullptr) noexcept {
  void* sym = dlsym(handle, primary);
  if (!sym && fallback) sym = dlsym(handle, fallback);
  Fn fn = nullptr;
  if (sym) {
    static_assert(sizeof(Fn) == sizeof(void*),
                  "POSIX dlsym requires function pointer size == void*");
    std::memcpy(&fn, &sym, sizeof(fn));
  }
  return fn;
}

}  // namespace crossfade::vmm

#endif  // CROSSFADE_VMM_COMMON_H_
