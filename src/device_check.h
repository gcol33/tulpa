#ifndef TULPA_DEVICE_CHECK_H
#define TULPA_DEVICE_CHECK_H

#include "device.h"
#include "tulpa_stop.h"

namespace tulpa { namespace device {

// Raises a device status as an R error. Main thread only.
inline void stop_on_failure(const Status& status) {
    if (!status) tulpa::stop(status.message);
}

} }
#endif
