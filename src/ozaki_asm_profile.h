#ifndef OZAKI_ASM_PROFILE_H
#define OZAKI_ASM_PROFILE_H

#define OZAKI_ASM_A 1
#define OZAKI_ASM_B 2
#define OZAKI_ASM_C 3

/* Explicit profile A requires private experimental sources. */
#ifndef OZAKI_ASM_PROFILE
#define OZAKI_ASM_PROFILE OZAKI_ASM_B
#endif

#if OZAKI_ASM_PROFILE != OZAKI_ASM_A && OZAKI_ASM_PROFILE != OZAKI_ASM_B && OZAKI_ASM_PROFILE != OZAKI_ASM_C
#error "OZAKI_ASM_PROFILE must select A, B, or C"
#endif

/* Full DGEMM grids use a fixed set of flags and a variable row count.
 * The byte marker is private to the ordinary DGEMM planner. */
#define OZAKI_L3_GRID_FLAGS(pm) (11 | ((pm) << 4) | 256 | 512 | 1024 | 16384)
#define OZAKI_BYTE_PARTIALS (1 << 29)

#endif
