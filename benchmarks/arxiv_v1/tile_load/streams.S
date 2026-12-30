/* G3 controls only. The G2 kernel comes from the production object. */
.text
/* 32 consecutive 1 KiB loads per iteration, cycling through all registers.
 * Arguments: base, length in bytes, number of passes. */
.macro stream name, ins
.p2align 6
.globl \name
.type \name, @function
\name:
    mov $64,%r8d
    lea (%rdi,%rsi),%r9
1:  mov %rdi,%rax
.p2align 6
2:
    .set off,0
    .rept 4
    .irp reg,0,1,2,3,4,5,6,7
        \ins off(%rax,%r8),%tmm\reg
        .set off,off+1024
    .endr
    .endr
    add $32768,%rax
    cmp %r9,%rax
    jne 2b
    dec %edx
    jne 1b
    ret
.size \name,.-\name
.endm
stream loads_t1, tileloaddt1
stream loads_plain, tileloadd

/* G3b: 16 32-KiB panels per pass, 16 k-steps per panel. Same instruction
 * order as the steady AMX portion of AMX_ROW_MOD_BODY. No C I/O, reduction
 * or software prefetch. A mask (rdx) alone selects 32 vs 512 KiB. */
.p2align 6
.globl dot_stream
.type dot_stream, @function
dot_stream:
    mov $64,%r8d
    tilezero %tmm0
    tilezero %tmm1
    tilezero %tmm2
    tilezero %tmm3
1:  xor %r9d,%r9d
.p2align 6
2:  mov %r9,%rax
    and %rdx,%rax
    add %rdi,%rax
    lea (%rsi,%r9),%r10
    tileloadd (%rax,%r8),%tmm4
    tileloaddt1 (%r10,%r8),%tmm6
    tileloadd 1024(%rax,%r8),%tmm5
    .set off,0
    .rept 15
        tileloaddt1 off+1024(%r10,%r8),%tmm7
        tdpbssd %tmm6,%tmm4,%tmm0
        tdpbssd %tmm6,%tmm5,%tmm2
        tileloaddt1 off+2048(%r10,%r8),%tmm6
        tdpbssd %tmm7,%tmm4,%tmm1
        tileloadd off+2048(%rax,%r8),%tmm4
        tdpbssd %tmm7,%tmm5,%tmm3
        tileloadd off+3072(%rax,%r8),%tmm5
        .set off,off+2048
    .endr
    tileloaddt1 31744(%r10,%r8),%tmm7
    tdpbssd %tmm6,%tmm4,%tmm0
    tdpbssd %tmm6,%tmm5,%tmm2
    tdpbssd %tmm7,%tmm4,%tmm1
    tdpbssd %tmm7,%tmm5,%tmm3
    add $32768,%r9
    cmp $524288,%r9
    jne 2b
    dec %ecx
    jne 1b
    ret
.size dot_stream,.-dot_stream
.section .note.GNU-stack,"",@progbits
