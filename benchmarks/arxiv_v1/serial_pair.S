/* The build extracts KC_HALF, KC_PAIR and their permutation tables from
 * the archived production assembly. No second copy of the arithmetic. */
#include "kc_pair.inc"

/* Same KC_PAIR macro and permutation indices as the frozen production source.
   SysV x86-64. rdi src[1024], rsi old[1024], rdx dst[1024],
   ecx modulus, r8d magic, r9d (bit0 merge, bit1 NT). */
.text
.globl serial_reduce_pair
.type serial_reduce_pair,@function
serial_reduce_pair:
    push %rbx
    push %r12
    push %r15
    movq %rdi,%r11
    movq %rsi,%rbx
    movq %rdx,%r12
    movl $32,%r15d
    vpbroadcastd %ecx,%zmm0
    vpbroadcastb %ecx,%zmm7
    vpbroadcastd %r8d,%zmm1
    vpsrld $1,%zmm1,%zmm5
    cmpl $256,%ecx
    je .Leven
    vpslld $16,%zmm0,%zmm0
    vbroadcasti64x4 .Lkc_hi(%rip),%zmm6
    cmpl $0,%r9d
    je .Lfn_1_0
    cmpl $1,%r9d
    je .Lfn_1_1
    jmp .Lfn_1_3
.Leven:
    vbroadcasti64x4 .Lkc_lo(%rip),%zmm6
    cmpl $0,%r9d
    je .Lfn_0_0
    cmpl $1,%r9d
    je .Lfn_0_1
    jmp .Lfn_0_3
.Lfn_0_0:
    KC_PAIR 0, 0, 1
    jnz .Lfn_0_0
    jmp .Lexit_pair
.Lfn_0_1:
    KC_PAIR 0, 0, 2
    jnz .Lfn_0_1
    jmp .Lexit_pair
.Lfn_0_3:
    KC_PAIR 1, 0, 2
    jnz .Lfn_0_3
    jmp .Lexit_pair
.Lfn_1_0:
    KC_PAIR 0, 1, 1
    jnz .Lfn_1_0
    jmp .Lexit_pair
.Lfn_1_1:
    KC_PAIR 0, 1, 2
    jnz .Lfn_1_1
    jmp .Lexit_pair
.Lfn_1_3:
    KC_PAIR 1, 1, 2
    jnz .Lfn_1_3
    jmp .Lexit_pair
.Lexit_pair:
    pop %r15
    pop %r12
    pop %rbx
    ret
.size serial_reduce_pair, .-serial_reduce_pair
.section .note.GNU-stack,"",@progbits
