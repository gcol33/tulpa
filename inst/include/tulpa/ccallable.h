// ccallable.h
// How a model package reaches tulpa's registered C callables.
//
// R_GetCCallable() goes through the R API: it uses R's protect stack and raises
// an R error when the name is missing, so it is safe on R's main thread only.
// Every getter in the exported headers resolves its callable once, through
// ccallable::callable(), and keeps the pointer in a function-local std::atomic.
// The atomic is constant-initialized, so there is no initialization race, and
// a pointer stored on the main thread is read safely from any thread.
//
// The FIRST call of a getter must come from R's main thread. A first call from
// another thread throws std::logic_error instead of entering the R API; a
// package that only reaches a getter inside a parallel region calls it once on
// the main thread before the region. The main thread is the thread that loaded
// the DLL including this header: R loads packages on its main thread.

#ifndef TULPA_CCALLABLE_H
#define TULPA_CCALLABLE_H

#include <R_ext/Error.h>
#include <R_ext/Rdynload.h>
#include <atomic>
#include <stdexcept>
#include <string>
#include <thread>
#include "model_data.h"  // TULPA_ABI_VERSION

namespace tulpa {

namespace ccallable {

inline const std::thread::id loading_thread = std::this_thread::get_id();

inline void require_main_thread(const char* name) {
    if (std::this_thread::get_id() != loading_thread)
        throw std::logic_error(std::string("tulpa C callable '") + name +
            "' was first requested off R's main thread; call its getter once on "
            "the main thread before any parallel region.");
}

} // namespace ccallable

typedef int (*GetABIVersionFn)();

// ABI version check. Compares the version compiled into the model package
// (from these headers) against the version of the loaded tulpa DLL, so a
// struct layout change is an R error rather than a segfault. A mismatch is
// reported on every call; only a match is remembered.
inline void check_abi_version() {
    static std::atomic<bool> checked{false};
    if (checked.load(std::memory_order_acquire)) return;
    ccallable::require_main_thread("tulpa_get_abi_version");
    auto fn = (GetABIVersionFn)R_GetCCallable("tulpa", "tulpa_get_abi_version");
    int runtime_version = fn();
    if (runtime_version != TULPA_ABI_VERSION) {
        Rf_error(
            "tulpa ABI mismatch: model package compiled against version %d "
            "but tulpa DLL is version %d. Reinstall both packages.",
            TULPA_ABI_VERSION, runtime_version
        );
    }
    checked.store(true, std::memory_order_release);
}

namespace ccallable {

// The callable `name` of `package`, resolved on first use after the ABI check
// and kept in `slot`.
template <typename Fn>
inline Fn callable(std::atomic<Fn>& slot, const char* package, const char* name) {
    Fn fn = slot.load(std::memory_order_acquire);
    if (fn) return fn;
    require_main_thread(name);
    check_abi_version();
    fn = reinterpret_cast<Fn>(R_GetCCallable(package, name));
    slot.store(fn, std::memory_order_release);
    return fn;
}

} // namespace ccallable
} // namespace tulpa

#endif // TULPA_CCALLABLE_H
