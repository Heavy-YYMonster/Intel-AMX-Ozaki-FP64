#ifndef OZAKI_MXP_INTERNAL_H
#define OZAKI_MXP_INTERNAL_H

#include <stdint.h>

typedef struct {
    double factor_ms;
    double solve_ms;
    double ir_ms;
    double overlap_ms; /* Panel window intersected with the union of concurrent update work. */
    int ir_iters;
    int native_panels;
    int lapack_panels;
    int lookahead_launches;
    int prefactored_panels;
} ozaki_mxp_stage_trace_t;

/* Diagnostics from the last solver call on this thread. Stage is 1..3. */
int ozaki_mxp_last_stage_trace(int stage, ozaki_mxp_stage_trace_t *out);
void ozaki_mxp_last_col_residual_stats(uint64_t *hits, uint64_t *alloc_fallbacks);

#endif
