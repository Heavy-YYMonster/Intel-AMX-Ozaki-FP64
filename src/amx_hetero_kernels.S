#include "ozaki_asm_profile.h"

#if OZAKI_ASM_PROFILE != OZAKI_ASM_C
    .text

/* Signed Barrett reduction for a loaded 16-lane vector. */
.macro MOD_REDUCE_ODD zmm_src
    vpsrlq  $32, \zmm_src, %zmm17
    vpmuldq %zmm1, \zmm_src, %zmm18
    vpmuldq %zmm1, %zmm17, %zmm19
    vpsrlq  $32, %zmm18, %zmm18
    vpblendmd %zmm19, %zmm18, %zmm18{%k7}
    vpmulld %zmm0, %zmm18, %zmm18
    vpsubd  %zmm18, \zmm_src, \zmm_src
    vpmovd2m \zmm_src, %k2
    vpaddd  %zmm0, \zmm_src, \zmm_src{%k2}
    vpcmpnltd %zmm0, \zmm_src, %k3
    vpsubd  %zmm0, \zmm_src, \zmm_src{%k3}
.endm

.macro MOD_DO_16_ODD addr_disp, zmm_src, dst_disp
    vmovdqu64 \addr_disp(%r11), \zmm_src
    MOD_REDUCE_ODD \zmm_src
    vpmovdb \zmm_src, \dst_disp(%r12)
.endm

/* NT streaming store macros for 2-row paired 64B writes (stride == 32, 64B aligned prev_u8) */
.macro MOD_DO_16_TO_XMM mode_odd, addr_disp, xmm_dst
    vmovdqu64 \addr_disp(%r11), %zmm16
    .if \mode_odd
        MOD_REDUCE_ODD %zmm16
    .endif
    vpmovdb %zmm16, \xmm_dst
.endm

#if OZAKI_ASM_PROFILE == OZAKI_ASM_A
#define OZAKI_LEGACY_SECTION 1
#include "amx_ablation_kernels.S"
#undef OZAKI_LEGACY_SECTION
#endif

/* ============================================================================
 * 5. Macro-Row Fused 3-Tile-Preloaded AMX 2x2 Microkernel (+ L1d/L2 Prefetch)
 *    void amx_2x2_row_swpipe3_pf_asm(const amx_row_pf_args_t *args);
 *    void amx_2x2_row_swpipe3_pf_ab_asm(const amx_row_pf_ab_args_t *args);
 *
 * Register allocation (0 stack spills inside row_swpipe3_pf K-loop):
 *   %rdi = ap cursor (reset to 0(%r13) each tile)
 *   %rsi = bp cursor (reset to %r9 after %r9 += bp_step)
 *   %rcx = k_rem (k_tiles - 1 down to 0)
 *   %r10 = 64 (constant AMX A/B tile stride)
 *   %r13 = args (const amx_row_pf_args_t * / amx_row_pf_ab_args_t *)
 *   %r14 = c_pf_ptr (prefetcht0 next 4 KiB C tile)
 *   %r15 = c_pf_rem (16/8/4 down to 0 depending on k_tiles)
 *   %r12 = pf_l2_ptr (prefetcht1 ap_next, persists across n_sub)
 *   %rbx = pf_l2_rem (pf_l2_steps down to 0, persists across n_sub)
 *   %rbp = pf_l2_stride (constant)
 *   %r8  = c_cur (steps += c_step per tile)
 *   %r9  = bp_cur (steps += bp_step per tile)
 *   %rdx = c_stride_bytes (128 row-major OR 64 4-tile contiguous [t0][t2][t1][t3])
 *   %rax = n_rem (n_sub down to 1)
 *   %r11 = scratch (free throughout K-loop; c_cur+16*ldc in c128 epilogue)
 * ============================================================================ */

.macro ROW_LOAD_C base_reg, tmp_reg, stride_reg, c64
    .if \c64
        tileloadd (\base_reg, \stride_reg, 1), %tmm0
        tileloadd 0x400(\base_reg, \stride_reg, 1), %tmm2
        tileloadd 0x800(\base_reg, \stride_reg, 1), %tmm1
        tileloadd 0xc00(\base_reg, \stride_reg, 1), %tmm3
    .else
        movq    \stride_reg, \tmp_reg
        shlq    $4, \tmp_reg
        addq    \base_reg, \tmp_reg
        tileloadd (\base_reg, \stride_reg, 1), %tmm0
        tileloadd (\tmp_reg, \stride_reg, 1), %tmm2
        tileloadd 0x40(\base_reg, \stride_reg, 1), %tmm1
        tileloadd 0x40(\tmp_reg, \stride_reg, 1), %tmm3
    .endif
.endm

.macro ROW_ZERO_C
    tilezero %tmm0
    tilezero %tmm2
    tilezero %tmm1
    tilezero %tmm3
.endm

.macro ROW_PF_L2_STEP
    testq   %rbx, %rbx
    jle     .L_rpfl4_skip_\@
    prefetcht1 0(%r12)
    cmpq    $128, %rbp
    jb      .L_rpfl4_adv_\@
    prefetcht1 64(%r12)
    cmpq    $256, %rbp
    jb      .L_rpfl4_adv_\@
    prefetcht1 128(%r12)
    prefetcht1 192(%r12)
.L_rpfl4_adv_\@:
    addq    %rbp, %r12
    decq    %rbx
.L_rpfl4_skip_\@:
.endm

.macro PREFETCH_C_LINES base_reg, offset, spacing=64
    prefetcht0 \offset(\base_reg)
    prefetcht0 (\offset + \spacing)(\base_reg)
    prefetcht0 (\offset + 2 * \spacing)(\base_reg)
    prefetcht0 (\offset + 3 * \spacing)(\base_reg)
.endm

/* KC=640 gives ten bursts before the next 4 KiB C tile. In mode 1
 * cover one line in each KiB per burst, up to 16 lines per KiB.
 * Modes 2 and 3 still fetch consecutive 512 and 1024 B bursts. */
.macro ROW_PF_C_SLOT slot, cpf_mode, check_rcx=0, do_adv=0
    .if \cpf_mode == 3 || (\cpf_mode == 2 && \slot < 2) || (\cpf_mode == 1 && \slot == 0)
        .if \cpf_mode == 1 && \check_rcx
            cmpq    $18, %rcx
            ja      .L_rpfc_skip_\@
        .endif
        testq   %r15, %r15
        jle     .L_rpfc_skip_\@
        .if \cpf_mode == 1
            PREFETCH_C_LINES %r14, 0, 1024
            .if \do_adv
                addq    $64, %r14
                decq    %r15
            .endif
        .else
            PREFETCH_C_LINES %r14, (256 * \slot)
            .if \do_adv && ((\cpf_mode == 2 && \slot == 1) || (\cpf_mode == 3 && \slot == 3))
                addq    $(256 * (\slot + 1)), %r14
                decq    %r15
            .endif
        .endif
    .L_rpfc_skip_\@:
    .endif
.endm

.macro ROW_SWPIPE3_PF_ONE cpf_mode, check_rcx, disp_b1, disp_b0_next, disp_a0_next, disp_a1_next, load_b_ins
    \load_b_ins \disp_b1(%rsi, %r10, 1), %tmm7
    tdpbssd %tmm6, %tmm4, %tmm0
    ROW_PF_C_SLOT 0, \cpf_mode, \check_rcx, 1
    tdpbssd %tmm6, %tmm5, %tmm2
    .if \cpf_mode == 3
        ROW_PF_C_SLOT 1, 3, 0, 1
    .endif
    \load_b_ins \disp_b0_next(%rsi, %r10, 1), %tmm6
    ROW_PF_L2_STEP
    tdpbssd %tmm7, %tmm4, %tmm1
    .if \cpf_mode == 3
        ROW_PF_C_SLOT 2, 3
    .endif
    tileloadd \disp_a0_next(%rdi, %r10, 1), %tmm4
    tdpbssd %tmm7, %tmm5, %tmm3
    .if \cpf_mode == 2
        ROW_PF_C_SLOT 1, 2, 0, 1
    .else
        ROW_PF_C_SLOT 3, \cpf_mode, 0, 1
    .endif
    tileloadd \disp_a1_next(%rdi, %r10, 1), %tmm5
.endm

.macro ROW_SWPIPE3_PF_BODY do_load_c, cpf_mode, load_b_ins
    /* 3-tile preload for tile 0 */
    tileloadd (%rdi, %r10, 1), %tmm4
    \load_b_ins (%rsi, %r10, 1), %tmm6
    tileloadd 0x400(%rdi, %r10, 1), %tmm5

    .p2align 4
.L_rpf_tile_\@:
    subq    $1, %rcx
    jz      .L_rpf_epi_check_\@

    .if \cpf_mode == 3
        cmpq    $2, %rcx
        jb      .L_rpf_check1_\@
        .p2align 4
    .L_rpf_main2_\@:
        ROW_SWPIPE3_PF_ONE \cpf_mode, 0, 0x400, 0x800,  0x800,  0xc00,  \load_b_ins
        ROW_SWPIPE3_PF_ONE \cpf_mode, 0, 0xc00, 0x1000, 0x1000, 0x1400, \load_b_ins
        addq    $0x1000, %rdi
        addq    $0x1000, %rsi
        subq    $2, %rcx
        cmpq    $2, %rcx
        jae     .L_rpf_main2_\@
    .else
        cmpq    $4, %rcx
        jb      .L_rpf_check2_\@
        .p2align 4
    .L_rpf_main4_\@:
        ROW_SWPIPE3_PF_ONE \cpf_mode, 1, 0x400,  0x800,  0x800,  0xc00,  \load_b_ins
        ROW_SWPIPE3_PF_ONE \cpf_mode, 1, 0xc00,  0x1000, 0x1000, 0x1400, \load_b_ins
        ROW_SWPIPE3_PF_ONE \cpf_mode, 1, 0x1400, 0x1800, 0x1800, 0x1c00, \load_b_ins
        ROW_SWPIPE3_PF_ONE \cpf_mode, 1, 0x1c00, 0x2000, 0x2000, 0x2400, \load_b_ins
        addq    $0x2000, %rdi
        addq    $0x2000, %rsi
        subq    $4, %rcx
        cmpq    $4, %rcx
        jae     .L_rpf_main4_\@

    .L_rpf_check2_\@:
        cmpq    $2, %rcx
        jb      .L_rpf_check1_\@
        ROW_SWPIPE3_PF_ONE \cpf_mode, 0, 0x400, 0x800,  0x800,  0xc00,  \load_b_ins
        ROW_SWPIPE3_PF_ONE \cpf_mode, 0, 0xc00, 0x1000, 0x1000, 0x1400, \load_b_ins
        addq    $0x1000, %rdi
        addq    $0x1000, %rsi
        subq    $2, %rcx
    .endif

.L_rpf_check1_\@:
    testq   %rcx, %rcx
    jz      .L_rpf_epi_check_\@
    ROW_SWPIPE3_PF_ONE \cpf_mode, 0, 0x400, 0x800, 0x800, 0xc00, \load_b_ins
    addq    $0x800, %rdi
    addq    $0x800, %rsi

.L_rpf_epi_check_\@:
    cmpq    $1, %rax
    je      .L_rpf_last_epi_\@

    /* Non-last tile epilogue: overlap tile j+1 A0/B0/A1 + C0/C2 load with tile j tilestored */
    \load_b_ins 0x400(%rsi, %r10, 1), %tmm7
    movq     0(%r13), %rdi               /* ap for tile j+1 */
    addq    64(%r13), %r9                /* bp_cur += bp_step */
    movq    %r9, %rsi                    /* bp for tile j+1 */
    tdpbssd %tmm6, %tmm4, %tmm0
    ROW_PF_C_SLOT 0, \cpf_mode, 0, 0
    tdpbssd %tmm6, %tmm5, %tmm2
    ROW_PF_C_SLOT 1, \cpf_mode, 0, 0
    \load_b_ins (%rsi, %r10, 1), %tmm6   /* preload B0(0) of tile j+1 */
    ROW_PF_L2_STEP
    movq    %r8, %rcx                    /* old c_cur */
    addq    72(%r13), %r8                /* new c_cur = old c_cur + c_step */
    cmpq    $64, %rdx
    je      .L_rpf_ne_c64_\@

    movq    %rdx, %r11
    shlq    $4, %r11
    addq    %rcx, %r11                   /* old c_cur + 16 * c_stride_bytes */
    tdpbssd %tmm7, %tmm4, %tmm1
    ROW_PF_C_SLOT 2, \cpf_mode
    tileloadd (%rdi, %r10, 1), %tmm4     /* preload A0(0) of tile j+1 */
    tilestored %tmm0, (%rcx, %rdx, 1)    /* store old tmm0 */
    tdpbssd %tmm7, %tmm5, %tmm3
    ROW_PF_C_SLOT 3, \cpf_mode, 0, 0
    .if \do_load_c
        tileloadd (%r8, %rdx, 1), %tmm0
    .else
        tilezero %tmm0
    .endif
    tilestored %tmm2, (%r11, %rdx, 1)    /* store old tmm2 */
    tileloadd 0x400(%rdi, %r10, 1), %tmm5 /* preload A1(0) of tile j+1 */
    tilestored %tmm1, 0x40(%rcx, %rdx, 1) /* store old tmm1 */
    .if \do_load_c
        movq    %rdx, %rcx
        shlq    $4, %rcx
        addq    %r8, %rcx                /* new c_cur + 16 * c_stride_bytes */
        tileloadd (%rcx, %rdx, 1), %tmm2
        tilestored %tmm3, 0x40(%r11, %rdx, 1)
        tileloadd 0x40(%r8, %rdx, 1), %tmm1
        tileloadd 0x40(%rcx, %rdx, 1), %tmm3
    .else
        tilezero %tmm2
        tilestored %tmm3, 0x40(%r11, %rdx, 1)
        tilezero %tmm1
        tilezero %tmm3
    .endif
    jmp     .L_rpf_ne_cdone_\@

.L_rpf_ne_c64_\@:
    tdpbssd %tmm7, %tmm4, %tmm1
    ROW_PF_C_SLOT 2, \cpf_mode
    tileloadd (%rdi, %r10, 1), %tmm4     /* preload A0(0) of tile j+1 */
    tilestored %tmm0, (%rcx, %rdx, 1)    /* store old tmm0 */
    tdpbssd %tmm7, %tmm5, %tmm3
    ROW_PF_C_SLOT 3, \cpf_mode, 0, 0
    .if \do_load_c
        tileloadd (%r8, %rdx, 1), %tmm0
    .else
        tilezero %tmm0
    .endif
    tilestored %tmm2, 0x400(%rcx, %rdx, 1) /* store old tmm2 */
    tileloadd 0x400(%rdi, %r10, 1), %tmm5  /* preload A1(0) of tile j+1 */
    tilestored %tmm1, 0x800(%rcx, %rdx, 1) /* store old tmm1 */
    .if \do_load_c
        tileloadd 0x400(%r8, %rdx, 1), %tmm2
        tilestored %tmm3, 0xc00(%rcx, %rdx, 1)
        tileloadd 0x800(%r8, %rdx, 1), %tmm1
        tileloadd 0xc00(%r8, %rdx, 1), %tmm3
    .else
        tilezero %tmm2
        tilestored %tmm3, 0xc00(%rcx, %rdx, 1)
        tilezero %tmm1
        tilezero %tmm3
    .endif

.L_rpf_ne_cdone_\@:
    decq    %rax

    .if \do_load_c
        /* Setup c_pf for tile j+1 (tile j+2, or c_next_after if tile j+1 is the last tile) */
        xorl    %r15d, %r15d
        cmpq    $1, %rax
        je      .L_rpf_cpfn_last_\@
        movq    %r8, %r14
        addq    72(%r13), %r14
        movl    $(32 >> \cpf_mode), %r15d
        jmp     .L_rpf_cpfn_done_\@
    .L_rpf_cpfn_last_\@:
        movq    80(%r13), %r14
        testq   %r14, %r14
        jz      .L_rpf_cpfn_done_\@
        movl    $(32 >> \cpf_mode), %r15d
    .L_rpf_cpfn_done_\@:
    .endif

    movq    24(%r13), %rcx               /* reload k_tiles */
    jmp     .L_rpf_tile_\@

.L_rpf_last_epi_\@:
    /* Final tile (n_rem == 1): never read past bp_cur or c_cur */
    \load_b_ins 0x400(%rsi, %r10, 1), %tmm7
    tdpbssd %tmm6, %tmm4, %tmm0
    ROW_PF_C_SLOT 0, \cpf_mode, 0, 0
    tdpbssd %tmm6, %tmm5, %tmm2
    ROW_PF_C_SLOT 1, \cpf_mode, 0, 0
    ROW_PF_L2_STEP
    cmpq    $64, %rdx
    je      .L_rpf_le_c64_\@

    movq    %rdx, %r11
    shlq    $4, %r11
    addq    %r8, %r11
    tdpbssd %tmm7, %tmm4, %tmm1
    ROW_PF_C_SLOT 2, \cpf_mode
    tilestored %tmm0, (%r8, %rdx, 1)
    tdpbssd %tmm7, %tmm5, %tmm3
    ROW_PF_C_SLOT 3, \cpf_mode, 0, 0
    tilestored %tmm2, (%r11, %rdx, 1)
    tilestored %tmm1, 0x40(%r8, %rdx, 1)
    tilestored %tmm3, 0x40(%r11, %rdx, 1)
    jmp     .L_rpf_le_done_\@

.L_rpf_le_c64_\@:
    tdpbssd %tmm7, %tmm4, %tmm1
    ROW_PF_C_SLOT 2, \cpf_mode
    tilestored %tmm0, (%r8, %rdx, 1)
    tdpbssd %tmm7, %tmm5, %tmm3
    ROW_PF_C_SLOT 3, \cpf_mode, 0, 0
    tilestored %tmm2, 0x400(%r8, %rdx, 1)
    tilestored %tmm1, 0x800(%r8, %rdx, 1)
    tilestored %tmm3, 0xc00(%r8, %rdx, 1)
.L_rpf_le_done_\@:
.endm

.macro ROW_PF_DISPATCH_PFL do_load_c, cpf_mode, load_b_ins
    ROW_SWPIPE3_PF_BODY \do_load_c, \cpf_mode, \load_b_ins
    jmp     .Lrowpf_ret
.endm

    .p2align 6
    .globl amx_2x2_row_swpipe3_pf_asm
    .type amx_2x2_row_swpipe3_pf_asm, @function
amx_2x2_row_swpipe3_pf_asm:
    pushq   %rbx
    pushq   %rbp
    pushq   %r12
    pushq   %r13
    pushq   %r14
    pushq   %r15

    movq    %rdi, %r13
    movq    24(%r13), %rcx     /* k_tiles */
    testq   %rcx, %rcx
    jle     .Lrowpf_ret
    movq    56(%r13), %rax     /* n_sub */
    testq   %rax, %rax
    jle     .Lrowpf_ret

    movq     8(%r13), %r9      /* bp_cur = bp */
    movq    16(%r13), %r8      /* c_cur  = c_inout */
    movq    32(%r13), %rdx     /* c_stride_bytes */

    /* Setup pf_l2 across the macro-row */
    xorl    %ebx, %ebx
    movq    88(%r13), %r12     /* pf_l2 */
    movq    96(%r13), %rbp     /* pf_l2_stride */
    testq   %r12, %r12
    jz      .Lrowpf_pfl_done
    testq   %rbp, %rbp
    jle     .Lrowpf_pfl_done
    movq    104(%r13), %r11    /* pf_l2_steps */
    testq   %r11, %r11
    jle     .Lrowpf_pfl_done
    movq    %r11, %rbx
.Lrowpf_pfl_done:

    movq     0(%r13), %rdi     /* ap */
    movq    %r9, %rsi          /* bp = bp_cur */
    movl    $64, %r10d

    /* Dispatch on load_c (0 vs !=0) to completely eliminate spurious c_pf & branches on load_c==0 */
    cmpq    $0, 40(%r13)       /* load_c */
    jz      .Lrowpf_zero_c0

    cmpq    $64, %rdx
    je      .Lrowpf_loadc0_64
    ROW_LOAD_C %r8, %r11, %rdx, 0
    jmp     .Lrowpf_loadc0_done
.Lrowpf_loadc0_64:
    ROW_LOAD_C %r8, %r11, %rdx, 1
.Lrowpf_loadc0_done:

    /* Setup c_pf for tile 0 (%r15 = 1 if active else 0, scaled per cpf_mode below) */
    xorl    %r15d, %r15d
    cmpq    $1, %rax
    je      .Lrowpf_cpf0_last
    movq    %r8, %r14
    addq    72(%r13), %r14     /* c_cur + c_step */
    movl    $1, %r15d
    jmp     .Lrowpf_cpf0_done
.Lrowpf_cpf0_last:
    movq    80(%r13), %r14     /* c_next_after */
    testq   %r14, %r14
    jz      .Lrowpf_cpf0_done
    movl    $1, %r15d
.Lrowpf_cpf0_done:

    cmpq    $8, %rcx
    jb      .Lrowpf_lc1_lt8
    shll    $4, %r15d          /* rem = 16 or 0 */
    cmpq    $0, 48(%r13)
    jnz     .Lrowpf_lc1_ge16_sb1
    ROW_PF_DISPATCH_PFL 1, 1, tileloadd
.Lrowpf_lc1_ge16_sb1:
    ROW_PF_DISPATCH_PFL 1, 1, tileloaddt1

.Lrowpf_lc1_lt8:
    shll    $2, %r15d          /* rem = 4 or 0 */
    cmpq    $0, 48(%r13)
    jz      .Lrowpf_lc1_lt8_sb0
    ROW_PF_DISPATCH_PFL 1, 3, tileloaddt1
.Lrowpf_lc1_lt8_sb0:
    ROW_PF_DISPATCH_PFL 1, 3, tileloadd

.Lrowpf_zero_c0:
    ROW_ZERO_C
    cmpq    $0, 48(%r13)       /* stream_b */
    jz      .Lrowpf_lc0_sb0
    ROW_PF_DISPATCH_PFL 0, 0, tileloaddt1
.Lrowpf_lc0_sb0:
    ROW_PF_DISPATCH_PFL 0, 0, tileloadd

.Lrowpf_ret:
    popq    %r15
    popq    %r14
    popq    %r13
    popq    %r12
    popq    %rbp
    popq    %rbx
    ret
    .size amx_2x2_row_swpipe3_pf_asm, .-amx_2x2_row_swpipe3_pf_asm

#if OZAKI_ASM_PROFILE == OZAKI_ASM_A
#define OZAKI_LEGACY_SECTION 2
#include "amx_ablation_kernels.S"
#undef OZAKI_LEGACY_SECTION
#endif

/* ============================================================================
 * 6. Macro-Row Fused AMX 2x2 || Barrett Mod m_t (n_sub consecutive 32x32 tiles)
 *    void amx_2x2_row_mod_asm(const amx_row_mod_args_t *args);
 *
 * Supports both c_stride_bytes == 128 (row-major 32x32) and c_stride_bytes == 64
 * (4-tile contiguous [tmm0][tmm2][tmm1][tmm3]: col0 at 0(%r11), col1 at 0x800(%r11)).
 *
 * Register allocation:
 *   %rdi = ap cursor (reset to 0(%r13) each tile)
 *   %rsi = bp cursor (updated from 0(%rsp) += bp_step each tile)
 *   %rcx = k_rem (k_tiles - 1 down to 0)
 *   %r10 = 64 (constant AMX A/B tile stride)
 *   %r13 = args (const amx_row_mod_args_t *)
 *   %r11 = prev_c cursor (advances += 32(%r13) per row)
 *   %r12 = prev_u8 cursor (advances += %r14 cached, += 64 NT)
 *   %r14 = u8_row_stride (constant)
 *   %r15 = rows_left (32 down to 0)
 *   %rbx = c_pf_ptr (prefetcht0 next 4 KiB C tile when load_c != 0)
 *   %rax = c_pf_rem (16/8/4 down to 0; also tile-boundary scratch after epilogue)
 *   %rbp = pf_l2_ptr (prefetcht1 ap_next, persists across n_sub)
 *   %r8  = c_cur (steps += c_step per tile)
 *   %r9  = u8_cur (steps += u8_step per tile)
 *   %rdx = n_rem (n_sub down to 1)
 *   0(%rsp) = bp_cur, 8(%rsp) = pf_l2_end, 16(%rsp) = c_pf_budget (16/8/4/0)
 *   %zmm0 = mod_m, %zmm1 = mod_magic, %k7 = 0xAAAA (constant across macro-row)
 *   Clobbers: %zmm5..7, %zmm16..22, %k2, %k3; executes vzeroupper once on exit
 * ============================================================================ */

.macro ROW_MOD_STORE_C base_reg, tmp_reg, stride_reg, c64
    .if \c64
        tilestored %tmm0, (\base_reg, \stride_reg, 1)
        tilestored %tmm2, 0x400(\base_reg, \stride_reg, 1)
        tilestored %tmm1, 0x800(\base_reg, \stride_reg, 1)
        tilestored %tmm3, 0xc00(\base_reg, \stride_reg, 1)
    .else
        movq    \stride_reg, \tmp_reg
        shlq    $4, \tmp_reg
        addq    \base_reg, \tmp_reg
        tilestored %tmm0, (\base_reg, \stride_reg, 1)
        tilestored %tmm2, (\tmp_reg, \stride_reg, 1)
        tilestored %tmm1, 0x40(\base_reg, \stride_reg, 1)
        tilestored %tmm3, 0x40(\tmp_reg, \stride_reg, 1)
    .endif
.endm

/* Byte offset to column 16 in row-major or four contiguous 16x16 tiles. */
#define ROW_MOD_RIGHT_COL(c64) (64 + (2048 - 64) * (c64))

.macro ROW_MOD_1ROW_UNCOND mode_odd, c64
    .if \mode_odd
        MOD_DO_16_ODD 0, %zmm16, 0
        MOD_DO_16_ODD ROW_MOD_RIGHT_COL(\c64), %zmm16, 16
    .else
        vmovdqu64 0(%r11), %zmm16
        vpmovdb %zmm16, 0(%r12)
        vmovdqu64 ROW_MOD_RIGHT_COL(\c64)(%r11), %zmm17
        vpmovdb %zmm17, 16(%r12)
    .endif
    addq    32(%r13), %r11
    addq    %r14, %r12
    decq    %r15
.endm

.macro ROW_MOD_TRY_1ROW mode_odd, c64
    testq   %r15, %r15
    jle     .L_rm_tr_skip_\@
    ROW_MOD_1ROW_UNCOND \mode_odd, \c64
.L_rm_tr_skip_\@:
.endm

.macro ROW_MOD_NT_EVEN_ROW mode_odd, c64
    testq   %r15, %r15
    jle     .L_rm_nte_skip_\@
    MOD_DO_16_TO_XMM \mode_odd, 0, %xmm20
    MOD_DO_16_TO_XMM \mode_odd, ROW_MOD_RIGHT_COL(\c64), %xmm21
    vinserti32x4 $1, %xmm21, %zmm20, %zmm20
    addq    32(%r13), %r11
    decq    %r15
.L_rm_nte_skip_\@:
.endm

.macro ROW_MOD_NT_ODD_ROW mode_odd, c64
    testq   %r15, %r15
    jle     .L_rm_nto_skip_\@
    MOD_DO_16_TO_XMM \mode_odd, 0, %xmm21
    vinserti32x4 $2, %xmm21, %zmm20, %zmm20
    MOD_DO_16_TO_XMM \mode_odd, ROW_MOD_RIGHT_COL(\c64), %xmm21
    vinserti32x4 $3, %xmm21, %zmm20, %zmm20
    vmovntdq %zmm20, (%r12)
    addq    32(%r13), %r11
    addq    $64, %r12
    decq    %r15
.L_rm_nto_skip_\@:
.endm

/* Reduce a fresh signed dot of at most 1024 terms. Let H=2^16,
 * mu=round(H^2/m), z=x*mu+floor(mu/2). Keeping the high word of
 * (z mod H^2) and multiplying high by m gives x mod m. Indeed
 * E=(m*mu-H^2)*x + m*(floor(mu/2) - (z mod H)) lies in [0,H^2):
 * |m*mu-H^2|<=127, |x|<=2^24, so 33215<=E<=H^2-16744768.
 * Longer dots or restored i32 accumulators require MOD_REDUCE_ODD. */
.macro KC_HALF addr, dest, odd
    vmovdqu64 \addr, \dest
    .if \odd
        vpmulld  %zmm1, \dest, \dest
        vpaddd   %zmm5, \dest, \dest
        vpmulhuw %zmm0, \dest, \dest
    .endif
.endm

/* Each K step retires two predecessor rows, or none on the first tile.
 * VPERMT2B takes byte 2 of each dword (high-word product by m), or
 * byte 0 for mod 256. Join the two low halves in row order. */
.macro KC_PAIR nt, odd, kc
    KC_HALF (%r11), %zmm16, \odd
    KC_HALF 2048(%r11), %zmm17, \odd
    KC_HALF 64(%r11), %zmm18, \odd
    KC_HALF 2112(%r11), %zmm19, \odd
    vpermt2b %zmm17, %zmm6, %zmm16
    vpermt2b %zmm19, %zmm6, %zmm18
    vshufi64x2 $0x44, %zmm18, %zmm16, %zmm16
    .if \kc == 2
        .if \odd
            /* Merge the previous 64 bytes after reducing the fresh dot.
             * d = m - old is in [1,m] for residues from the preceding pass.
             * Only a raw byte above m needs the wrap correction. */
            vpsubb  (%rbx), %zmm7, %zmm20
            jmp     .Lcmp_d_\@
        .Lwrap_d_\@:
            vpaddb  %zmm7, %zmm20, %zmm20{%k2}
        .Lcmp_d_\@:
            vpcmpub $6, %zmm7, %zmm20, %k2
            kortestq %k2, %k2
            jnz     .Lwrap_d_\@
            /* For 0 <= d <= m, x-d needs at most one correction. */
            vpcmpub $1, %zmm20, %zmm16, %k3
            vpsubb  %zmm20, %zmm16, %zmm16
            vpaddb  %zmm7, %zmm16, %zmm16{%k3}
        .else
            vpaddb  (%rbx), %zmm16, %zmm16
        .endif
    .endif
    .if \nt
        vmovntdq %zmm16, (%r12)
    .else
        vmovdqu64 %zmm16, (%r12)
    .endif
    .if \kc == 2
        addq    $64, %rbx
    .endif
    addq    $128, %r11
    addq    $64, %r12
    subq    $2, %r15
.endm

.macro ROW_MOD_TRY_ROW use_nt, mode_odd, c64, pair_row, kc, first=0
    .if \kc
        .if \first
            testq   %r15, %r15
            jz      .Lskip_\@
            KC_PAIR \use_nt, \mode_odd, \kc
.Lskip_\@:
        .endif
    .elseif \use_nt
        ROW_MOD_NT_\pair_row\()_ROW \mode_odd, \c64
    .else
        ROW_MOD_TRY_1ROW \mode_odd, \c64
    .endif
.endm

.macro ROW_MOD_DRAIN_STEP use_nt, mode_odd, c64, kc
    .if \kc
        KC_PAIR \use_nt, \mode_odd, \kc
    .elseif \use_nt
        ROW_MOD_NT_EVEN_ROW \mode_odd, \c64
        ROW_MOD_NT_ODD_ROW \mode_odd, \c64
    .else
        ROW_MOD_1ROW_UNCOND \mode_odd, \c64
    .endif
.endm

.macro ROW_MOD_DRAIN use_nt, mode_odd, c64, kc
.L_rm_drain_\@:
    testq   %r15, %r15
    jle     .L_rm_drain_done_\@
    ROW_MOD_DRAIN_STEP \use_nt, \mode_odd, \c64, \kc
    jmp     .L_rm_drain_\@
.L_rm_drain_done_\@:
.endm

.macro ROW_MOD_PF_C do_adv, kc
    .if \kc
        .exitm
    .endif
    cmpq    $15, %rcx
    ja      .L_rm_pfc_skip_\@
    testq   %rax, %rax
    jle     .L_rm_pfc_skip_\@
    PREFETCH_C_LINES %rbx, 0
    .if \do_adv
        addq    $256, %rbx
        decq    %rax
    .endif
.L_rm_pfc_skip_\@:
.endm

.macro ROW_MOD_PF_L2 kc
    cmpq    8(%rsp), %rbp
    jae     .L_rm_pfl_skip_\@
    prefetcht1 0(%rbp)
    /* Byte partials need one hint per 128 B. Keep the i32 cadence. */
    .if !\kc
        cmpq    $128, 168(%r13)
        jb      .L_rm_pfl_adv_\@
        prefetcht1 64(%rbp)
    .endif
    cmpq    $256, 168(%r13)
    jb      .L_rm_pfl_adv_\@
    prefetcht1 128(%rbp)
    .if !\kc
        prefetcht1 192(%rbp)
    .endif
.L_rm_pfl_adv_\@:
    addq    168(%r13), %rbp
.L_rm_pfl_skip_\@:
.endm

.macro AMX_ROW_MOD_BODY use_nt, mode_odd, load_b_ins, c64, kc=0
    /* 3-tile preload for tile 0 */
    tileloadd (%rdi, %r10, 1), %tmm4
    \load_b_ins (%rsi, %r10, 1), %tmm6
    tileloadd 0x400(%rdi, %r10, 1), %tmm5

    .p2align 4
.L_rm_tile_\@:
    subq    $1, %rcx
    jz      .L_rm_epi_check_\@
    .p2align 4
.L_rm_main_\@:
    \load_b_ins 0x400(%rsi, %r10, 1), %tmm7
    tdpbssd %tmm6, %tmm4, %tmm0
    ROW_MOD_PF_C 1, \kc
    ROW_MOD_TRY_ROW \use_nt, \mode_odd, \c64, EVEN, \kc, 1

    tdpbssd %tmm6, %tmm5, %tmm2
    ROW_MOD_TRY_ROW \use_nt, \mode_odd, \c64, ODD, \kc

    \load_b_ins 0x800(%rsi, %r10, 1), %tmm6
    tdpbssd %tmm7, %tmm4, %tmm1
    ROW_MOD_PF_L2 \kc
    tileloadd 0x800(%rdi, %r10, 1), %tmm4
    ROW_MOD_TRY_ROW \use_nt, \mode_odd, \c64, EVEN, \kc

    tdpbssd %tmm7, %tmm5, %tmm3
    tileloadd 0xc00(%rdi, %r10, 1), %tmm5
    ROW_MOD_TRY_ROW \use_nt, \mode_odd, \c64, ODD, \kc

    addq    $0x800, %rdi
    addq    $0x800, %rsi
    decq    %rcx
    jnz     .L_rm_main_\@

.L_rm_epi_check_\@:
    cmpq    $1, %rdx
    je      .L_rm_last_epi_\@
    .if !\kc
    testq   %r15, %r15
    jle     .L_rm_epi_fast_\@
    .endif

    /* Non-last tile slow epilogue (%r15 > 0, e.g. k_tiles <= 8): drain prev_c BEFORE tilestored */
    \load_b_ins 0x400(%rsi, %r10, 1), %tmm7
    movq     0(%r13), %rdi               /* ap for tile j+1 */
    movq    0(%rsp), %rsi                /* bp_cur of tile j */
    addq    64(%r13), %rsi               /* bp_cur + bp_step = bp for tile j+1 */
    movq    %rsi, 0(%rsp)                /* save bp_cur of tile j+1 */

    tdpbssd %tmm6, %tmm4, %tmm0
    ROW_MOD_PF_C 0, \kc
    ROW_MOD_TRY_ROW \use_nt, \mode_odd, \c64, EVEN, \kc, 1

    tdpbssd %tmm6, %tmm5, %tmm2
    \load_b_ins (%rsi, %r10, 1), %tmm6   /* preload B0(0) of tile j+1 */
    ROW_MOD_TRY_ROW \use_nt, \mode_odd, \c64, ODD, \kc

    tdpbssd %tmm7, %tmm4, %tmm1
    ROW_MOD_PF_L2 \kc
    tileloadd (%rdi, %r10, 1), %tmm4     /* preload A0(0) of tile j+1 */
    ROW_MOD_TRY_ROW \use_nt, \mode_odd, \c64, EVEN, \kc

    tdpbssd %tmm7, %tmm5, %tmm3
    tileloadd 0x400(%rdi, %r10, 1), %tmm5 /* preload A1(0) of tile j+1 */
    ROW_MOD_TRY_ROW \use_nt, \mode_odd, \c64, ODD, \kc

    /* Drain remaining rows of prev_c */
    ROW_MOD_DRAIN \use_nt, \mode_odd, \c64, \kc

    /* Store tile j (consume-matching order 0, 2, 1, 3) to c_cur (%r8) */
    movq    32(%r13), %rax               /* c_stride_bytes */
    ROW_MOD_STORE_C %r8, %r11, %rax, \c64

    /* Tile j becomes prev_c / prev_u8 for tile j+1 */
    movq    %r8, %r11
    movq    %r9, %r12
    movl    $32, %r15d

    /* Advance c_cur and u8_cur to tile j+1, decrement n_rem */
    .if !\kc
        addq    72(%r13), %r8
    .endif
    addq    104(%r13), %r9
    decq    %rdx
    .if \kc
        .if \kc == 2
            movq    16(%rsp), %rbx
            movq    192(%r13), %rax
            addq    %rax, 16(%rsp)
        .endif
        xorq    16(%r13), %r8
        xorq    208(%r13), %r8
        ROW_ZERO_C
    .else
    /* Load or zero C for tile j+1 in consume order (0, 2, 1, 3) — preserve %r11! */
    cmpq    $0, 40(%r13)
    jz      .L_rm_zero_cn_\@
    ROW_LOAD_C %r8, %rcx, %rax, \c64

    /* Setup c_pf for tile j+1 (only when load_c != 0) */
    xorl    %eax, %eax
    cmpq    $1, %rdx
    je      .L_rm_cpfn_last_\@
    movq    %r8, %rbx
    addq    72(%r13), %rbx
    movl    $16, %eax
    jmp     .L_rm_cpfn_done_\@
.L_rm_cpfn_last_\@:
    movq    152(%r13), %rbx              /* c_next_after */
    testq   %rbx, %rbx
    jz      .L_rm_cpfn_done_\@
    movl    $16, %eax
    jmp     .L_rm_cpfn_done_\@
.L_rm_zero_cn_\@:
    ROW_ZERO_C
    xorl    %eax, %eax
.L_rm_cpfn_done_\@:
    .endif
    movq    24(%r13), %rcx               /* reload k_tiles */
    jmp     .L_rm_tile_\@

    .if !\kc
.L_rm_epi_fast_\@:
    /* Non-last tile fast epilogue (%r15 <= 0, prev_c already drained; race-free even if c_step==0) */
    \load_b_ins 0x400(%rsi, %r10, 1), %tmm7
    movq     0(%r13), %rdi               /* ap for tile j+1 */
    movq    0(%rsp), %rsi                /* bp_cur of tile j */
    addq    64(%r13), %rsi               /* bp_cur + bp_step */
    movq    %rsi, 0(%rsp)                /* save bp_cur of tile j+1 */
    tdpbssd %tmm6, %tmm4, %tmm0
    ROW_MOD_PF_C 0, \kc
    tdpbssd %tmm6, %tmm5, %tmm2
    \load_b_ins (%rsi, %r10, 1), %tmm6   /* preload B0(0) of tile j+1 */
    ROW_MOD_PF_L2 \kc
    movq    32(%r13), %rax               /* c_stride_bytes */
    movq    %r8, %r11                    /* old c_cur -> prev_c for tile j+1 */
    movq    %r9, %r12                    /* old u8_cur -> prev_u8 for tile j+1 */
    addq    72(%r13), %r8                /* new c_cur = old c_cur + c_step */
    addq    104(%r13), %r9               /* new u8_cur = old u8_cur + u8_step */
    .if \c64
        tdpbssd %tmm7, %tmm4, %tmm1
        tileloadd (%rdi, %r10, 1), %tmm4
        tilestored %tmm0, (%r11, %rax, 1)
        tdpbssd %tmm7, %tmm5, %tmm3
        cmpq    $0, 40(%r13)
        jz      .L_rm_fast_zc64_\@
        tileloadd (%r8, %rax, 1), %tmm0
        tilestored %tmm2, 0x400(%r11, %rax, 1)
        tileloadd 0x400(%rdi, %r10, 1), %tmm5
        tilestored %tmm1, 0x800(%r11, %rax, 1)
        tileloadd 0x400(%r8, %rax, 1), %tmm2
        tilestored %tmm3, 0xc00(%r11, %rax, 1)
        tileloadd 0x800(%r8, %rax, 1), %tmm1
        tileloadd 0xc00(%r8, %rax, 1), %tmm3
        jmp     .L_rm_fast_cset_\@
    .L_rm_fast_zc64_\@:
        tilezero %tmm0
        tilestored %tmm2, 0x400(%r11, %rax, 1)
        tileloadd 0x400(%rdi, %r10, 1), %tmm5
        tilestored %tmm1, 0x800(%r11, %rax, 1)
        tilezero %tmm2
        tilestored %tmm3, 0xc00(%r11, %rax, 1)
        tilezero %tmm1
        tilezero %tmm3
        jmp     .L_rm_fast_zdone_\@
    .else
        movq    %rax, %r15
        shlq    $4, %r15
        addq    %r11, %r15               /* old c_cur + 16 * c_stride_bytes */
        tdpbssd %tmm7, %tmm4, %tmm1
        tileloadd (%rdi, %r10, 1), %tmm4
        tilestored %tmm0, (%r11, %rax, 1)
        tdpbssd %tmm7, %tmm5, %tmm3
        cmpq    $0, 40(%r13)
        jz      .L_rm_fast_zc128_\@
        tileloadd (%r8, %rax, 1), %tmm0
        tilestored %tmm2, (%r15, %rax, 1)
        tileloadd 0x400(%rdi, %r10, 1), %tmm5
        tilestored %tmm1, 0x40(%r11, %rax, 1)
        movq    %rax, %rcx
        shlq    $4, %rcx
        addq    %r8, %rcx
        tileloadd (%rcx, %rax, 1), %tmm2
        tilestored %tmm3, 0x40(%r15, %rax, 1)
        tileloadd 0x40(%r8, %rax, 1), %tmm1
        tileloadd 0x40(%rcx, %rax, 1), %tmm3
        jmp     .L_rm_fast_cset_\@
    .L_rm_fast_zc128_\@:
        tilezero %tmm0
        tilestored %tmm2, (%r15, %rax, 1)
        tileloadd 0x400(%rdi, %r10, 1), %tmm5
        tilestored %tmm1, 0x40(%r11, %rax, 1)
        tilezero %tmm2
        tilestored %tmm3, 0x40(%r15, %rax, 1)
        tilezero %tmm1
        tilezero %tmm3
        jmp     .L_rm_fast_zdone_\@
    .endif
.L_rm_fast_cset_\@:
    movl    $32, %r15d
    decq    %rdx
    xorl    %eax, %eax
    cmpq    $1, %rdx
    je      .L_rm_f_cpfn_last_\@
    movq    %r8, %rbx
    addq    72(%r13), %rbx
    movl    $16, %eax
    jmp     .L_rm_f_done_\@
.L_rm_f_cpfn_last_\@:
    movq    152(%r13), %rbx
    testq   %rbx, %rbx
    jz      .L_rm_f_done_\@
    movl    $16, %eax
    jmp     .L_rm_f_done_\@
.L_rm_fast_zdone_\@:
    movl    $32, %r15d
    decq    %rdx
    xorl    %eax, %eax
.L_rm_f_done_\@:
    movq    24(%r13), %rcx
    jmp     .L_rm_tile_\@

    .endif
.L_rm_last_epi_\@:
    .if !\kc
    testq   %r15, %r15
    jle     .L_rm_last_fast_\@
    .endif
    /* Final tile slow path (n_rem == 1, %r15 > 0): never read past bp_cur or c_cur */
    \load_b_ins 0x400(%rsi, %r10, 1), %tmm7
    tdpbssd %tmm6, %tmm4, %tmm0
    ROW_MOD_PF_C 0, \kc
    ROW_MOD_TRY_ROW \use_nt, \mode_odd, \c64, EVEN, \kc, 1

    tdpbssd %tmm6, %tmm5, %tmm2
    ROW_MOD_TRY_ROW \use_nt, \mode_odd, \c64, ODD, \kc

    tdpbssd %tmm7, %tmm4, %tmm1
    ROW_MOD_PF_L2 \kc
    ROW_MOD_TRY_ROW \use_nt, \mode_odd, \c64, EVEN, \kc

    tdpbssd %tmm7, %tmm5, %tmm3
    ROW_MOD_TRY_ROW \use_nt, \mode_odd, \c64, ODD, \kc

    /* Drain remaining rows of prev_c (tile n_sub-2 or prev_c_in) before storing tile n_sub-1 */
    ROW_MOD_DRAIN \use_nt, \mode_odd, \c64, \kc

    /* Store final tile n_sub-1 to c_cur (%r8) */
    movq    32(%r13), %rax               /* c_stride_bytes */
    ROW_MOD_STORE_C %r8, %r11, %rax, \c64
    jmp     .L_rm_last_red_chk_\@

    .if !\kc
.L_rm_last_fast_\@:
    /* Final tile fast path (%r15 <= 0): overlap tilestored tmm0/tmm2 with tdpbssd tmm1/tmm3 */
    \load_b_ins 0x400(%rsi, %r10, 1), %tmm7
    tdpbssd %tmm6, %tmm4, %tmm0
    ROW_MOD_PF_C 0, \kc
    tdpbssd %tmm6, %tmm5, %tmm2
    ROW_MOD_PF_L2 \kc
    movq    32(%r13), %rax               /* c_stride_bytes */
    .if \c64
        tdpbssd %tmm7, %tmm4, %tmm1
        tilestored %tmm0, (%r8, %rax, 1)
        tdpbssd %tmm7, %tmm5, %tmm3
        tilestored %tmm2, 0x400(%r8, %rax, 1)
        tilestored %tmm1, 0x800(%r8, %rax, 1)
        tilestored %tmm3, 0xc00(%r8, %rax, 1)
    .else
        movq    %rax, %r11
        shlq    $4, %r11
        addq    %r8, %r11
        tdpbssd %tmm7, %tmm4, %tmm1
        tilestored %tmm0, (%r8, %rax, 1)
        tdpbssd %tmm7, %tmm5, %tmm3
        tilestored %tmm2, (%r11, %rax, 1)
        tilestored %tmm1, 0x40(%r8, %rax, 1)
        tilestored %tmm3, 0x40(%r11, %rax, 1)
    .endif

    .endif
.L_rm_last_red_chk_\@:
    .if \kc == 2
        movq    16(%rsp), %rbx
    .endif
    /* Optional final tile reduction into u8_cur (%r9) when reduce_last != 0 */
    cmpq    $0, 144(%r13)
    jz      .L_rm_done_\@
    movq    %r8, %r11
    movq    %r9, %r12
    movl    $32, %r15d
.L_rm_last_red_\@:
    ROW_MOD_DRAIN_STEP \use_nt, \mode_odd, \c64, \kc
    testq   %r15, %r15
    jg      .L_rm_last_red_\@
.L_rm_done_\@:
.endm

.macro AMX_ROW_MOD_DISP use_nt, mode_odd, load_b_ins
    cmpq    $64, 32(%r13)
    je      .L_rm_c64_\@
    AMX_ROW_MOD_BODY \use_nt, \mode_odd, \load_b_ins, 0
    jmp     .Lrm_ret_avx
.L_rm_c64_\@:
    AMX_ROW_MOD_BODY \use_nt, \mode_odd, \load_b_ins, 1
    jmp     .Lrm_ret_avx
.endm

    .p2align 6
    .globl amx_2x2_row_mod_asm
    .type amx_2x2_row_mod_asm, @function
amx_2x2_row_mod_asm:
#if OZAKI_ASM_PROFILE == OZAKI_ASM_B
    xorl    %r10d, %r10d
.Lrm_enter:
#endif
    pushq   %rbx
    pushq   %rbp
    pushq   %r12
    pushq   %r13
    pushq   %r14
    pushq   %r15
    subq    $24, %rsp          /* 0(%rsp)=bp_cur, 8(%rsp)=pf_l2_end, 16(%rsp)=c_pf_budget */

    movq    %rdi, %r13
    movq    24(%r13), %rcx     /* k_tiles */
    testq   %rcx, %rcx
    jle     .Lrm_ret_noavx
    movq    56(%r13), %rdx     /* n_sub */
    testq   %rdx, %rdx
    jle     .Lrm_ret_noavx

    /* Unconditionally initialize Barrett constants for the entire macro-row */
    vpbroadcastd 120(%r13), %zmm0   /* mod_m */
    vpbroadcastd 124(%r13), %zmm1   /* mod_magic */
    movl    $0xAAAA, %eax
    kmovw   %eax, %k7

    movq    16(%r13), %r8      /* c_cur  = c_inout */
    movq    96(%r13), %r9      /* u8_cur = u8_out */
    movq     8(%r13), %rax     /* bp_cur = bp */
    movq    %rax, 0(%rsp)
    movq    112(%r13), %r14    /* u8_row_stride */

    /* Load or zero C for tile 0 in consume order (tmm0, tmm2, tmm1, tmm3) */
    cmpq    $0, 40(%r13)       /* load_c */
    jz      .Lrm_zero_c0
    movq    32(%r13), %rax     /* c_stride_bytes */
    cmpq    $64, %rax
    je      .Lrm_loadc0_64
    ROW_LOAD_C %r8, %r11, %rax, 0
    jmp     .Lrm_c0_done
.Lrm_loadc0_64:
    ROW_LOAD_C %r8, %r11, %rax, 1
    jmp     .Lrm_c0_done
.Lrm_zero_c0:
    ROW_ZERO_C
.Lrm_c0_done:

    /* Setup pf_l2 pointer (%rbp) and pf_l2_end (8(%rsp)), capping steps at n_sub * k_tiles */
    xorl    %ebp, %ebp
    movq    %rbp, 8(%rsp)
    movq    160(%r13), %rax    /* pf_l2 */
    testq   %rax, %rax
    jz      .Lrm_pfl_done
    movq    168(%r13), %r11    /* pf_l2_stride */
    testq   %r11, %r11
    jle     .Lrm_pfl_done
    movq    176(%r13), %r12    /* pf_l2_steps */
    testq   %r12, %r12
    jle     .Lrm_pfl_done
    movq    %rdx, %rbx         /* n_sub */
    imulq   %rcx, %rbx         /* n_sub * k_tiles */
    cmpq    %rbx, %r12
    cmovgq  %rbx, %r12
    imulq   %r11, %r12         /* total_bytes */
    movq    %rax, %rbp         /* pf_l2_ptr */
    addq    %r12, %rax         /* pf_l2_end */
    movq    %rax, 8(%rsp)
.Lrm_pfl_done:

    /* Setup prev_c / prev_u8 / rows_left for tile 0 */
    xorl    %r15d, %r15d
    movq    80(%r13), %r11     /* prev_c_in */
    testq   %r11, %r11
    jz      .Lrm_prev0_done
    movq    88(%r13), %r12     /* prev_u8_in */
    movl    $32, %r15d
.Lrm_prev0_done:

    /* Setup c_pf for tile 0 (256 B/iter, zero stack read in loop) */
    xorl    %eax, %eax
    cmpq    $0, 40(%r13)
    jz      .Lrm_cpf0_done
    cmpq    $1, %rdx
    je      .Lrm_cpf0_last
    movq    %r8, %rbx
    addq    72(%r13), %rbx     /* c_cur + c_step */
    movl    $16, %eax
    jmp     .Lrm_cpf0_done
.Lrm_cpf0_last:
    movq    152(%r13), %rbx    /* c_next_after */
    testq   %rbx, %rbx
    jz      .Lrm_cpf0_done
    movl    $16, %eax
.Lrm_cpf0_done:

    /* Verify NT store alignment preconditions (safe fallback to cached if misaligned) */
    xorl    %esi, %esi
    cmpq    $0, 136(%r13)      /* use_nt_u8 */
    jz      .Lrm_go_cached
    cmpq    $32, %r14          /* u8_row_stride == 32? */
    jne     .Lrm_go_cached
    testq   %r11, %r11         /* prev_c_in != NULL? */
    jz      1f
    orq     %r12, %rsi         /* prev_u8_in */
1:
    cmpq    $1, %rdx           /* n_sub > 1? */
    ja      2f
    cmpq    $0, 144(%r13)      /* reduce_last != 0? */
    jz      3f
    orq     %r9, %rsi          /* u8_out */
    jmp     3f
2:
    orq     %r9, %rsi          /* u8_out */
    orq     104(%r13), %rsi    /* u8_step */
3:
    testq   $63, %rsi
    jnz     .Lrm_go_cached

    /* NT 64B streaming store path */
    movq     0(%r13), %rdi
    movq    0(%rsp), %rsi
#if OZAKI_ASM_PROFILE == OZAKI_ASM_B
    testl   %r10d, %r10d
    jnz     .Lkc_nt
#endif
    movl    $64, %r10d
    cmpq    $0, 128(%r13)      /* slice_idx */
    jz      .Lrm_nt_even
    cmpq    $0, 48(%r13)       /* stream_b */
    jz      .Lrm_nt_odd_sb0
    AMX_ROW_MOD_DISP 1, 1, tileloaddt1
.Lrm_nt_odd_sb0:
    AMX_ROW_MOD_DISP 1, 1, tileloadd
.Lrm_nt_even:
    cmpq    $0, 48(%r13)
    jz      .Lrm_nt_even_sb0
    AMX_ROW_MOD_DISP 1, 0, tileloaddt1
.Lrm_nt_even_sb0:
    AMX_ROW_MOD_DISP 1, 0, tileloadd

.Lrm_go_cached:
    movq     0(%r13), %rdi
    movq    0(%rsp), %rsi
#if OZAKI_ASM_PROFILE == OZAKI_ASM_B
    testl   %r10d, %r10d
    jnz     .Lkc_cache
#endif
    movl    $64, %r10d
    cmpq    $0, 128(%r13)      /* slice_idx */
    jz      .Lrm_ca_even
    cmpq    $0, 48(%r13)       /* stream_b */
    jz      .Lrm_ca_odd_sb0
    AMX_ROW_MOD_DISP 0, 1, tileloaddt1
.Lrm_ca_odd_sb0:
    AMX_ROW_MOD_DISP 0, 1, tileloadd
.Lrm_ca_even:
    cmpq    $0, 48(%r13)
    jz      .Lrm_ca_even_sb0
    AMX_ROW_MOD_DISP 0, 0, tileloaddt1
.Lrm_ca_even_sb0:
    AMX_ROW_MOD_DISP 0, 0, tileloadd

.Lrm_ret_avx:
    vzeroupper
.Lrm_ret_noavx:
    addq    $24, %rsp
    popq    %r15
    popq    %r14
    popq    %r13
    popq    %r12
    popq    %rbp
    popq    %rbx
    ret
    .size amx_2x2_row_mod_asm, .-amx_2x2_row_mod_asm

#if OZAKI_ASM_PROFILE == OZAKI_ASM_B
/* Fresh dot products. The c_pf stack slot holds the old byte cursor.
 * Reuse the same AMX main loop, cross-row carry and final drain. */
.macro BYTE_PASS nt, odd
    .if !\nt
        cmpq    $0, 184(%r13)
        jne     .Lmerge_\@
        AMX_ROW_MOD_BODY \nt, \odd, tileloaddt1, 1, 1
        jmp     .Lrm_ret_avx
.Lmerge_\@:
    .endif
    AMX_ROW_MOD_BODY \nt, \odd, tileloaddt1, 1, 2
    jmp     .Lrm_ret_avx
.endm

.macro BYTE_ROW nt
    vpbroadcastb 120(%r13), %zmm7
    movl    $64, %r10d
    movq    200(%r13), %rbx
    movq    184(%r13), %rax
    movq    %rax, 16(%rsp)
    vpsrld  $1, %zmm1, %zmm5
    cmpl    $256, 120(%r13)
    je      .Llow_\@
    vpslld  $16, %zmm0, %zmm0      /* multiply high words in place */
    vbroadcasti64x4 .Lkc_hi(%rip), %zmm6
    BYTE_PASS \nt, 1
.Llow_\@:
    vbroadcasti64x4 .Lkc_lo(%rip), %zmm6
    BYTE_PASS \nt, 0
.endm

    .p2align 6
    .globl amx_2x2_row_kc_asm
    .hidden amx_2x2_row_kc_asm
    .type amx_2x2_row_kc_asm, @function
amx_2x2_row_kc_asm:
    movl    $1, %r10d
    jmp     .Lrm_enter
.Lkc_nt:
    /* The first pass only writes a local cached state. */
    cmpq    $0, 184(%r13)
    je      .Lkc_cache
    BYTE_ROW 1
.Lkc_cache:
    BYTE_ROW 0
    .size amx_2x2_row_kc_asm, .-amx_2x2_row_kc_asm
    .pushsection .rodata
    .p2align 5
.Lkc_hi:
    .byte 2,6,10,14,18,22,26,30,34,38,42,46,50,54,58,62
    .byte 66,70,74,78,82,86,90,94,98,102,106,110,114,118,122,126
.Lkc_lo:
    .byte 0,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60
    .byte 64,68,72,76,80,84,88,92,96,100,104,108,112,116,120,124
    .popsection
#endif

#if OZAKI_ASM_PROFILE == OZAKI_ASM_A
#define OZAKI_LEGACY_SECTION 3
#include "amx_ablation_kernels.S"
#undef OZAKI_LEGACY_SECTION
#endif
#endif

    .section .note.GNU-stack,"",@progbits
