// Copyright 2026 Crossfade Authors.
// Exception-free Status & thread-local error reporting for the C++17 Runtime.

#ifndef CROSSFADE_RUNTIME_STATUS_H_
#define CROSSFADE_RUNTIME_STATUS_H_

#include <string>
#include <utility>

namespace crossfade::runtime {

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

inline thread_local int g_tls_err_code = 0;
inline thread_local std::string g_tls_err_msg;

inline void ClearTlsError() noexcept {
  g_tls_err_code = 0;
  g_tls_err_msg.clear();
}

inline void SetTlsError(const Status& st) noexcept {
  g_tls_err_code = static_cast<int>(st.code());
  try {
    g_tls_err_msg = st.message();
  } catch (...) {
  }
}

inline int TlsErrorCode() noexcept { return g_tls_err_code; }
inline const char* TlsErrorMessage() noexcept { return g_tls_err_msg.c_str(); }

}  // namespace crossfade::runtime

#endif  // CROSSFADE_RUNTIME_STATUS_H_
