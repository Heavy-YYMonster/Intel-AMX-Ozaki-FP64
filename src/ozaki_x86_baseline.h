#ifndef OZAKI_X86_BASELINE_H
#define OZAKI_X86_BASELINE_H

/* The accelerated translation units and release build use -march=sapphirerapids.
 * Explicitly disable newer scalar and vector code generation on functions that
 * can execute before the preload capability check. */
#define OZAKI_X86_BASELINE_ARCH \
    "arch=x86-64,no-avx,no-amx-tile,no-amx-int8,no-amx-bf16,no-sse3,no-bmi,no-bmi2,no-popcnt,no-lzcnt,no-movbe,no-adx,no-sahf,no-cx16"
#define OZAKI_X86_BASELINE __attribute__((target(OZAKI_X86_BASELINE_ARCH)))

#endif
