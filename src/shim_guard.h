// shim_guard.h
// Exception guard for the extern "C" C-callable shim boundary. A C++
// exception must not unwind through the C ABI into a consumer package
// compiled elsewhere; the guard converts it to an R error at the boundary.
//
// The conversion is Rf_error, i.e. a longjmp: destructors of the CALLER's
// in-flight C++ frames do not run. Consumer packages should invoke the
// shims from frames without non-trivial locals (or wrap the call site and
// re-enter R state via Rcpp's boundary macros), and only from the R main
// thread.
//
// The message is copied out of the handler and Rf_error runs after it has
// ended. A longjmp out of a catch handler never ends the handler, so the
// exception object would stay allocated and remain the thread's current
// caught exception.

#ifndef TULPA_SHIM_GUARD_H
#define TULPA_SHIM_GUARD_H

#include <cstdio>
#include <exception>
#include <R_ext/Error.h>

#define TULPA_SHIM_GUARD_BEGIN {                                        \
    char tulpa_shim_error_[512] = {0};                                  \
    try {
#define TULPA_SHIM_GUARD_END(fn_name)                                   \
    } catch (const std::exception& e) {                                 \
        std::snprintf(tulpa_shim_error_, sizeof(tulpa_shim_error_),     \
                      "%s: %s", fn_name, e.what());                     \
    } catch (...) {                                                     \
        std::snprintf(tulpa_shim_error_, sizeof(tulpa_shim_error_),     \
                      "%s: unknown C++ exception", fn_name);            \
    }                                                                   \
    if (tulpa_shim_error_[0]) Rf_error("%s", tulpa_shim_error_);        \
    }

#endif // TULPA_SHIM_GUARD_H
