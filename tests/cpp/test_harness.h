// Copyright 2026 Crossfade Authors.
// GoogleTest-compatible zero-dependency offline test harness + shared helpers.

#ifndef CROSSFADE_TESTS_CPP_TEST_HARNESS_H_
#define CROSSFADE_TESTS_CPP_TEST_HARNESS_H_

#include <cmath>
#include <cstdio>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#if defined(CROSSFADE_USE_GTEST)
#include <gtest/gtest.h>
#else

namespace crossfade::testing {

struct TestCase {
  std::string name;
  std::function<void()> fn;
};

inline std::vector<TestCase>& Registry() {
  static std::vector<TestCase> cases;
  return cases;
}

inline int& FailureCount() {
  static int failures = 0;
  return failures;
}

struct Registrar {
  Registrar(const char* suite, const char* name, std::function<void()> fn) {
    Registry().push_back(TestCase{std::string(suite) + "." + name, std::move(fn)});
  }
};

template <typename T>
inline std::string FormatVal(const T& val) {
  std::ostringstream oss;
  if constexpr (std::is_enum_v<T>) {
    oss << static_cast<long long>(val);
  } else {
    oss << val;
  }
  return oss.str();
}

inline void ReportFailure(const char* file, int line, const std::string& msg) {
  ++FailureCount();
  std::fprintf(stderr, "  [FAIL] %s:%d: %s\n", file, line, msg.c_str());
}

}  // namespace crossfade::testing

#define TEST(suite, name)                                                     \
  static void cf_test_##suite##_##name();                                     \
  static ::crossfade::testing::Registrar cf_reg_##suite##_##name(             \
      #suite, #name, &cf_test_##suite##_##name);                              \
  static void cf_test_##suite##_##name()

#define EXPECT_TRUE(cond)                                                     \
  do {                                                                        \
    if (!(cond)) {                                                            \
      ::crossfade::testing::ReportFailure(__FILE__, __LINE__,                 \
                                          "EXPECT_TRUE(" #cond ")");          \
    }                                                                         \
  } while (0)

#define EXPECT_FALSE(cond) EXPECT_TRUE(!(cond))

#define EXPECT_EQ(a, b)                                                       \
  do {                                                                        \
    const auto _cf_a = (a);                                                   \
    const auto _cf_b = (b);                                                   \
    if (!(_cf_a == _cf_b)) {                                                  \
      ::crossfade::testing::ReportFailure(                                    \
          __FILE__, __LINE__,                                                 \
          "EXPECT_EQ(" #a ", " #b ") got " +                                  \
              ::crossfade::testing::FormatVal(_cf_a) + " vs " +               \
              ::crossfade::testing::FormatVal(_cf_b));                        \
    }                                                                         \
  } while (0)

#define EXPECT_NE(a, b) EXPECT_TRUE((a) != (b))
#define EXPECT_LT(a, b) EXPECT_TRUE((a) < (b))
#define EXPECT_LE(a, b) EXPECT_TRUE((a) <= (b))
#define EXPECT_GT(a, b) EXPECT_TRUE((a) > (b))
#define EXPECT_GE(a, b) EXPECT_TRUE((a) >= (b))

#define EXPECT_NEAR(a, b, tol)                                                \
  do {                                                                        \
    const double _cf_da = static_cast<double>(a);                             \
    const double _cf_db = static_cast<double>(b);                             \
    if (!(std::fabs(_cf_da - _cf_db) <= static_cast<double>(tol))) {          \
      std::ostringstream _oss;                                                \
      _oss << "EXPECT_NEAR(" #a ", " #b ", " #tol ") got " << _cf_da          \
           << " vs " << _cf_db;                                               \
      ::crossfade::testing::ReportFailure(__FILE__, __LINE__, _oss.str());    \
    }                                                                         \
  } while (0)

#define ASSERT_TRUE(cond)                                                     \
  do {                                                                        \
    if (!(cond)) {                                                            \
      ::crossfade::testing::ReportFailure(__FILE__, __LINE__,                 \
                                          "ASSERT_TRUE(" #cond ")");          \
      return;                                                                 \
    }                                                                         \
  } while (0)

#define ASSERT_FALSE(cond) ASSERT_TRUE(!(cond))

#define ASSERT_EQ(a, b)                                                       \
  do {                                                                        \
    const auto _cf_a = (a);                                                   \
    const auto _cf_b = (b);                                                   \
    if (!(_cf_a == _cf_b)) {                                                  \
      ::crossfade::testing::ReportFailure(                                    \
          __FILE__, __LINE__,                                                 \
          "ASSERT_EQ(" #a ", " #b ") got " +                                  \
              ::crossfade::testing::FormatVal(_cf_a) + " vs " +               \
              ::crossfade::testing::FormatVal(_cf_b));                        \
      return;                                                                 \
    }                                                                         \
  } while (0)

#define ASSERT_NE(a, b) ASSERT_TRUE((a) != (b))
#define ASSERT_LT(a, b) ASSERT_TRUE((a) < (b))
#define ASSERT_LE(a, b) ASSERT_TRUE((a) <= (b))
#define ASSERT_GT(a, b) ASSERT_TRUE((a) > (b))
#define ASSERT_GE(a, b) ASSERT_TRUE((a) >= (b))

inline int RunAllCrossfadeTests() {
  int passed = 0;
  int failed = 0;
  for (const auto& tc : ::crossfade::testing::Registry()) {
    const int before = ::crossfade::testing::FailureCount();
    tc.fn();
    if (::crossfade::testing::FailureCount() == before) {
      ++passed;
    } else {
      ++failed;
      std::fprintf(stderr, "[FAILED] %s\n", tc.name.c_str());
    }
  }
  std::printf("Crossfade C++ tests: %d passed, %d failed\n", passed, failed);
  return failed == 0 ? 0 : 1;
}

#endif  // CROSSFADE_USE_GTEST

#endif  // CROSSFADE_TESTS_CPP_TEST_HARNESS_H_
