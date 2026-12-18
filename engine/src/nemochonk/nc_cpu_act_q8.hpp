// engine/src/nemochonk/nc_cpu_act_q8.hpp - Minimal POD header for NcCpuActQ8_1 so wide-ISA TUs avoid STL headers.
#pragma once

#include <cstdint>

namespace strata::nemochonk {

// 40-byte CPU activation Q8_1 block (32 signed int8 quants + float scale d + exact float sum s = d * sum(qs))
struct NcCpuActQ8_1 {
    float d;
    float s;
    int8_t qs[32];
};

}  // namespace strata::nemochonk
