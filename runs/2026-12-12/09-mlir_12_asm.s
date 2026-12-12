	.att_syntax
	.file	"LLVMDialectModule"
	.section	.rodata.cst4,"aM",@progbits,4
	.p2align	2, 0x0                          # -- Begin function relu_mm
	.type	.LCPI0_0,@object
.LCPI0_0:
	.long	1                               # 0x1
	.size	.LCPI0_0, 4
	.type	.LCPI0_1,@object
.LCPI0_1:
	.long	2                               # 0x2
	.size	.LCPI0_1, 4
	.type	.LCPI0_2,@object
.LCPI0_2:
	.long	3                               # 0x3
	.size	.LCPI0_2, 4
	.type	.LCPI0_3,@object
.LCPI0_3:
	.long	4                               # 0x4
	.size	.LCPI0_3, 4
	.type	.LCPI0_4,@object
.LCPI0_4:
	.long	5                               # 0x5
	.size	.LCPI0_4, 4
	.type	.LCPI0_5,@object
.LCPI0_5:
	.long	6                               # 0x6
	.size	.LCPI0_5, 4
	.type	.LCPI0_6,@object
.LCPI0_6:
	.long	7                               # 0x7
	.size	.LCPI0_6, 4
	.text
	.globl	relu_mm
	.prefalign	4, .Lfunc_end0, nop
	.type	relu_mm,@function
relu_mm:                                # @relu_mm
	.cfi_startproc
# %bb.0:
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset %rbp, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register %rbp
	pushq	%r15
	pushq	%r14
	pushq	%r13
	pushq	%r12
	pushq	%rbx
	andq	$-128, %rsp
	subq	$256, %rsp                      # imm = 0x100
	movq	%rsp, %rbx
	.cfi_offset %rbx, -56
	.cfi_offset %r12, -48
	.cfi_offset %r13, -40
	.cfi_offset %r14, -32
	.cfi_offset %r15, -24
	movq	%rdx, 88(%rbx)                  # 8-byte Spill
	movq	%rdi, 96(%rbx)                  # 8-byte Spill
	movq	136(%rbp), %r13
	xorl	%ecx, %ecx
	vbroadcastss	.LCPI0_3(%rip), %zmm4   # zmm4 = [4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4]
	vbroadcastss	.LCPI0_4(%rip), %zmm5   # zmm5 = [5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5]
	vbroadcastss	.LCPI0_5(%rip), %zmm6   # zmm6 = [6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6]
	vbroadcastss	.LCPI0_6(%rip), %zmm7   # zmm7 = [7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7]
	jmp	.LBB0_1
	.p2align	4
.LBB0_29:                               #   in Loop: Header=BB0_1 Depth=1
	movq	112(%rbx), %rcx                 # 8-byte Reload
	addq	$8, %rcx
	movq	104(%rbx), %r13                 # 8-byte Reload
	addq	$8192, %r13                     # imm = 0x2000
	addq	$8192, 88(%rbx)                 # 8-byte Folded Spill
                                        # imm = 0x2000
.LBB0_1:                                # =>This Loop Header: Depth=1
                                        #     Child Loop BB0_3 Depth 2
                                        #       Child Loop BB0_6 Depth 3
                                        #       Child Loop BB0_9 Depth 3
                                        #       Child Loop BB0_11 Depth 3
                                        #         Child Loop BB0_14 Depth 4
                                        #         Child Loop BB0_17 Depth 4
                                        #       Child Loop BB0_21 Depth 3
                                        #       Child Loop BB0_24 Depth 3
                                        #       Child Loop BB0_27 Depth 3
	cmpq	$255, %rcx
	jg	.LBB0_30
# %bb.2:                                #   in Loop: Header=BB0_1 Depth=1
	movq	%rcx, 112(%rbx)                 # 8-byte Spill
	movq	40(%rbp), %r11
	movq	%r13, 104(%rbx)                 # 8-byte Spill
	xorl	%r8d, %r8d
	jmp	.LBB0_3
	.p2align	4
.LBB0_28:                               #   in Loop: Header=BB0_3 Depth=2
	addq	$32, %r8
	subq	$-128, %r13
	subq	$-128, %r11
.LBB0_3:                                #   Parent Loop BB0_1 Depth=1
                                        # =>  This Loop Header: Depth=2
                                        #       Child Loop BB0_6 Depth 3
                                        #       Child Loop BB0_9 Depth 3
                                        #       Child Loop BB0_11 Depth 3
                                        #         Child Loop BB0_14 Depth 4
                                        #         Child Loop BB0_17 Depth 4
                                        #       Child Loop BB0_21 Depth 3
                                        #       Child Loop BB0_24 Depth 3
                                        #       Child Loop BB0_27 Depth 3
	cmpq	$255, %r8
	jg	.LBB0_29
# %bb.4:                                #   in Loop: Header=BB0_3 Depth=2
	movq	%rsp, %rdx
	addq	$-1024, %rdx                    # imm = 0xFC00
	andq	$-128, %rdx
	movq	%rdx, %rsp
	movq	%rsp, %rax
	addq	$-1024, %rax                    # imm = 0xFC00
	andq	$-128, %rax
	movq	%rax, %rsp
	movq	%rsp, %r15
	addq	$-1024, %r15                    # imm = 0xFC00
	andq	$-128, %r15
	movq	%r15, %rsp
	movq	%rsp, %r14
	addq	$-1024, %r14                    # imm = 0xFC00
	andq	$-128, %r14
	movq	%r14, %rsp
	movq	%rsp, %r10
	addq	$-1024, %r10                    # imm = 0xFC00
	andq	$-128, %r10
	movq	%r10, %rsp
	vxorps	%xmm0, %xmm0, %xmm0
	vmovaps	%zmm0, 960(%rdx)
	vmovaps	%zmm0, 896(%rdx)
	vmovaps	%zmm0, 832(%rdx)
	vmovaps	%zmm0, 768(%rdx)
	vmovaps	%zmm0, 704(%rdx)
	vmovaps	%zmm0, 640(%rdx)
	vmovaps	%zmm0, 576(%rdx)
	vmovaps	%zmm0, 512(%rdx)
	vmovaps	%zmm0, 448(%rdx)
	vmovaps	%zmm0, 384(%rdx)
	vmovaps	%zmm0, 320(%rdx)
	vmovaps	%zmm0, 256(%rdx)
	vmovaps	%zmm0, 192(%rdx)
	vmovaps	%zmm0, 128(%rdx)
	vmovaps	%zmm0, 64(%rdx)
	vmovaps	%zmm0, (%rdx)
	xorl	%ecx, %ecx
	xorl	%esi, %esi
	cmpq	$7, %rsi
	jg	.LBB0_7
	.p2align	4
.LBB0_6:                                #   Parent Loop BB0_1 Depth=1
                                        #     Parent Loop BB0_3 Depth=2
                                        # =>    This Inner Loop Header: Depth=3
	vmovaps	(%rdx,%rcx), %zmm8
	vmovaps	64(%rdx,%rcx), %zmm9
	vmovups	%zmm9, 64(%r13,%rcx,8)
	vmovups	%zmm8, (%r13,%rcx,8)
	incq	%rsi
	subq	$-128, %rcx
	cmpq	$7, %rsi
	jle	.LBB0_6
.LBB0_7:                                #   in Loop: Header=BB0_3 Depth=2
	xorl	%ecx, %ecx
	xorl	%edx, %edx
	cmpq	$7, %rdx
	jg	.LBB0_10
	.p2align	4
.LBB0_9:                                #   Parent Loop BB0_1 Depth=1
                                        #     Parent Loop BB0_3 Depth=2
                                        # =>    This Inner Loop Header: Depth=3
	vmovups	(%r13,%rcx,8), %zmm8
	vmovups	64(%r13,%rcx,8), %zmm9
	vmovaps	%zmm9, 64(%rax,%rcx)
	vmovaps	%zmm8, (%rax,%rcx)
	incq	%rdx
	subq	$-128, %rcx
	cmpq	$7, %rdx
	jle	.LBB0_9
.LBB0_10:                               #   in Loop: Header=BB0_3 Depth=2
	vmovaps	960(%rax), %zmm8
	vmovaps	896(%rax), %zmm9
	vmovaps	832(%rax), %zmm10
	vmovaps	768(%rax), %zmm11
	vmovaps	704(%rax), %zmm12
	vmovaps	640(%rax), %zmm13
	vmovaps	576(%rax), %zmm14
	vmovaps	512(%rax), %zmm15
	vmovaps	448(%rax), %zmm16
	vmovaps	384(%rax), %zmm17
	vmovaps	320(%rax), %zmm18
	vmovaps	256(%rax), %zmm19
	vmovaps	(%rax), %zmm20
	vmovaps	64(%rax), %zmm21
	vmovaps	128(%rax), %zmm22
	vmovaps	192(%rax), %zmm23
	movq	%r11, 120(%rbx)                 # 8-byte Spill
	movq	88(%rbx), %r12                  # 8-byte Reload
	xorl	%eax, %eax
	jmp	.LBB0_11
	.p2align	4
.LBB0_18:                               #   in Loop: Header=BB0_11 Depth=3
	vmovaps	(%rdi), %zmm0
	vmovaps	64(%rdi), %zmm1
	vbroadcastss	%xmm31, %zmm2
	vfmadd231ps	%zmm0, %zmm2, %zmm20    # zmm20 = (zmm2 * zmm0) + zmm20
	vfmadd231ps	%zmm2, %zmm1, %zmm21    # zmm21 = (zmm1 * zmm2) + zmm21
	vbroadcastss	%xmm30, %zmm2
	vfmadd231ps	%zmm0, %zmm2, %zmm22    # zmm22 = (zmm2 * zmm0) + zmm22
	vfmadd231ps	%zmm2, %zmm1, %zmm23    # zmm23 = (zmm1 * zmm2) + zmm23
	vbroadcastss	%xmm29, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm18    # zmm18 = (zmm2 * zmm1) + zmm18
	vfmadd231ps	%zmm2, %zmm0, %zmm19    # zmm19 = (zmm0 * zmm2) + zmm19
	vbroadcastss	%xmm28, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm16    # zmm16 = (zmm2 * zmm1) + zmm16
	vfmadd231ps	%zmm2, %zmm0, %zmm17    # zmm17 = (zmm0 * zmm2) + zmm17
	vbroadcastss	%xmm27, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm14    # zmm14 = (zmm2 * zmm1) + zmm14
	vfmadd231ps	%zmm2, %zmm0, %zmm15    # zmm15 = (zmm0 * zmm2) + zmm15
	vbroadcastss	%xmm26, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm12    # zmm12 = (zmm2 * zmm1) + zmm12
	vfmadd231ps	%zmm2, %zmm0, %zmm13    # zmm13 = (zmm0 * zmm2) + zmm13
	vbroadcastss	%xmm25, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm10    # zmm10 = (zmm2 * zmm1) + zmm10
	vfmadd231ps	%zmm2, %zmm0, %zmm11    # zmm11 = (zmm0 * zmm2) + zmm11
	vbroadcastss	%xmm24, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm8     # zmm8 = (zmm2 * zmm1) + zmm8
	vmovaps	128(%rdi), %zmm1
	vfmadd231ps	%zmm0, %zmm2, %zmm9     # zmm9 = (zmm2 * zmm0) + zmm9
	vmovaps	192(%rdi), %zmm0
	vbroadcastss	.LCPI0_0(%rip), %zmm3   # zmm3 = [1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1]
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm31, %zmm3, %zmm2
	vfmadd231ps	%zmm0, %zmm2, %zmm21    # zmm21 = (zmm2 * zmm0) + zmm21
	vfmadd231ps	%zmm2, %zmm1, %zmm20    # zmm20 = (zmm1 * zmm2) + zmm20
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm30, %zmm3, %zmm2
	vfmadd231ps	%zmm0, %zmm2, %zmm23    # zmm23 = (zmm2 * zmm0) + zmm23
	vfmadd231ps	%zmm2, %zmm1, %zmm22    # zmm22 = (zmm1 * zmm2) + zmm22
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm29, %zmm3, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm19    # zmm19 = (zmm2 * zmm1) + zmm19
	vfmadd231ps	%zmm2, %zmm0, %zmm18    # zmm18 = (zmm0 * zmm2) + zmm18
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm28, %zmm3, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm17    # zmm17 = (zmm2 * zmm1) + zmm17
	vfmadd231ps	%zmm2, %zmm0, %zmm16    # zmm16 = (zmm0 * zmm2) + zmm16
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm27, %zmm3, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm15    # zmm15 = (zmm2 * zmm1) + zmm15
	vfmadd231ps	%zmm2, %zmm0, %zmm14    # zmm14 = (zmm0 * zmm2) + zmm14
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm26, %zmm3, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm13    # zmm13 = (zmm2 * zmm1) + zmm13
	vfmadd231ps	%zmm2, %zmm0, %zmm12    # zmm12 = (zmm0 * zmm2) + zmm12
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm25, %zmm3, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm11    # zmm11 = (zmm2 * zmm1) + zmm11
	vfmadd231ps	%zmm2, %zmm0, %zmm10    # zmm10 = (zmm0 * zmm2) + zmm10
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm24, %zmm3, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm9     # zmm9 = (zmm2 * zmm1) + zmm9
	vmovaps	320(%rdi), %zmm1
	vfmadd231ps	%zmm0, %zmm2, %zmm8     # zmm8 = (zmm2 * zmm0) + zmm8
	vmovaps	256(%rdi), %zmm0
	vbroadcastss	.LCPI0_1(%rip), %zmm3   # zmm3 = [2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2]
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm31, %zmm3, %zmm2
	vfmadd231ps	%zmm0, %zmm2, %zmm20    # zmm20 = (zmm2 * zmm0) + zmm20
	vfmadd231ps	%zmm2, %zmm1, %zmm21    # zmm21 = (zmm1 * zmm2) + zmm21
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm30, %zmm3, %zmm2
	vfmadd231ps	%zmm0, %zmm2, %zmm22    # zmm22 = (zmm2 * zmm0) + zmm22
	vfmadd231ps	%zmm2, %zmm1, %zmm23    # zmm23 = (zmm1 * zmm2) + zmm23
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm29, %zmm3, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm18    # zmm18 = (zmm2 * zmm1) + zmm18
	vfmadd231ps	%zmm2, %zmm0, %zmm19    # zmm19 = (zmm0 * zmm2) + zmm19
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm28, %zmm3, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm16    # zmm16 = (zmm2 * zmm1) + zmm16
	vfmadd231ps	%zmm2, %zmm0, %zmm17    # zmm17 = (zmm0 * zmm2) + zmm17
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm27, %zmm3, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm14    # zmm14 = (zmm2 * zmm1) + zmm14
	vfmadd231ps	%zmm2, %zmm0, %zmm15    # zmm15 = (zmm0 * zmm2) + zmm15
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm26, %zmm3, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm12    # zmm12 = (zmm2 * zmm1) + zmm12
	vfmadd231ps	%zmm2, %zmm0, %zmm13    # zmm13 = (zmm0 * zmm2) + zmm13
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm25, %zmm3, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm10    # zmm10 = (zmm2 * zmm1) + zmm10
	vfmadd231ps	%zmm2, %zmm0, %zmm11    # zmm11 = (zmm0 * zmm2) + zmm11
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm24, %zmm3, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm8     # zmm8 = (zmm2 * zmm1) + zmm8
	vmovaps	384(%rdi), %zmm1
	vfmadd231ps	%zmm0, %zmm2, %zmm9     # zmm9 = (zmm2 * zmm0) + zmm9
	vmovaps	448(%rdi), %zmm0
	vbroadcastss	.LCPI0_2(%rip), %zmm3   # zmm3 = [3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3]
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm31, %zmm3, %zmm2
	vfmadd231ps	%zmm0, %zmm2, %zmm21    # zmm21 = (zmm2 * zmm0) + zmm21
	vfmadd231ps	%zmm2, %zmm1, %zmm20    # zmm20 = (zmm1 * zmm2) + zmm20
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm30, %zmm3, %zmm2
	vfmadd231ps	%zmm0, %zmm2, %zmm23    # zmm23 = (zmm2 * zmm0) + zmm23
	vfmadd231ps	%zmm2, %zmm1, %zmm22    # zmm22 = (zmm1 * zmm2) + zmm22
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm29, %zmm3, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm19    # zmm19 = (zmm2 * zmm1) + zmm19
	vfmadd231ps	%zmm2, %zmm0, %zmm18    # zmm18 = (zmm0 * zmm2) + zmm18
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm28, %zmm3, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm17    # zmm17 = (zmm2 * zmm1) + zmm17
	vfmadd231ps	%zmm2, %zmm0, %zmm16    # zmm16 = (zmm0 * zmm2) + zmm16
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm27, %zmm3, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm15    # zmm15 = (zmm2 * zmm1) + zmm15
	vfmadd231ps	%zmm2, %zmm0, %zmm14    # zmm14 = (zmm0 * zmm2) + zmm14
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm26, %zmm3, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm13    # zmm13 = (zmm2 * zmm1) + zmm13
	vfmadd231ps	%zmm2, %zmm0, %zmm12    # zmm12 = (zmm0 * zmm2) + zmm12
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm25, %zmm3, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm11    # zmm11 = (zmm2 * zmm1) + zmm11
	vfmadd231ps	%zmm2, %zmm0, %zmm10    # zmm10 = (zmm0 * zmm2) + zmm10
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm24, %zmm3, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm9     # zmm9 = (zmm2 * zmm1) + zmm9
	vmovaps	576(%rdi), %zmm1
	vfmadd231ps	%zmm0, %zmm2, %zmm8     # zmm8 = (zmm2 * zmm0) + zmm8
	vmovaps	512(%rdi), %zmm0
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm31, %zmm4, %zmm2
	vfmadd231ps	%zmm0, %zmm2, %zmm20    # zmm20 = (zmm2 * zmm0) + zmm20
	vfmadd231ps	%zmm2, %zmm1, %zmm21    # zmm21 = (zmm1 * zmm2) + zmm21
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm30, %zmm4, %zmm2
	vfmadd231ps	%zmm0, %zmm2, %zmm22    # zmm22 = (zmm2 * zmm0) + zmm22
	vfmadd231ps	%zmm2, %zmm1, %zmm23    # zmm23 = (zmm1 * zmm2) + zmm23
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm29, %zmm4, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm18    # zmm18 = (zmm2 * zmm1) + zmm18
	vfmadd231ps	%zmm2, %zmm0, %zmm19    # zmm19 = (zmm0 * zmm2) + zmm19
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm28, %zmm4, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm16    # zmm16 = (zmm2 * zmm1) + zmm16
	vfmadd231ps	%zmm2, %zmm0, %zmm17    # zmm17 = (zmm0 * zmm2) + zmm17
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm27, %zmm4, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm14    # zmm14 = (zmm2 * zmm1) + zmm14
	vfmadd231ps	%zmm2, %zmm0, %zmm15    # zmm15 = (zmm0 * zmm2) + zmm15
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm26, %zmm4, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm12    # zmm12 = (zmm2 * zmm1) + zmm12
	vfmadd231ps	%zmm2, %zmm0, %zmm13    # zmm13 = (zmm0 * zmm2) + zmm13
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm25, %zmm4, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm10    # zmm10 = (zmm2 * zmm1) + zmm10
	vfmadd231ps	%zmm2, %zmm0, %zmm11    # zmm11 = (zmm0 * zmm2) + zmm11
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm24, %zmm4, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm8     # zmm8 = (zmm2 * zmm1) + zmm8
	vmovaps	640(%rdi), %zmm1
	vfmadd231ps	%zmm0, %zmm2, %zmm9     # zmm9 = (zmm2 * zmm0) + zmm9
	vmovaps	704(%rdi), %zmm0
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm31, %zmm5, %zmm2
	vfmadd231ps	%zmm0, %zmm2, %zmm21    # zmm21 = (zmm2 * zmm0) + zmm21
	vfmadd231ps	%zmm2, %zmm1, %zmm20    # zmm20 = (zmm1 * zmm2) + zmm20
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm30, %zmm5, %zmm2
	vfmadd231ps	%zmm0, %zmm2, %zmm23    # zmm23 = (zmm2 * zmm0) + zmm23
	vfmadd231ps	%zmm2, %zmm1, %zmm22    # zmm22 = (zmm1 * zmm2) + zmm22
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm29, %zmm5, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm19    # zmm19 = (zmm2 * zmm1) + zmm19
	vfmadd231ps	%zmm2, %zmm0, %zmm18    # zmm18 = (zmm0 * zmm2) + zmm18
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm28, %zmm5, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm17    # zmm17 = (zmm2 * zmm1) + zmm17
	vfmadd231ps	%zmm2, %zmm0, %zmm16    # zmm16 = (zmm0 * zmm2) + zmm16
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm27, %zmm5, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm15    # zmm15 = (zmm2 * zmm1) + zmm15
	vfmadd231ps	%zmm2, %zmm0, %zmm14    # zmm14 = (zmm0 * zmm2) + zmm14
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm26, %zmm5, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm13    # zmm13 = (zmm2 * zmm1) + zmm13
	vfmadd231ps	%zmm2, %zmm0, %zmm12    # zmm12 = (zmm0 * zmm2) + zmm12
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm25, %zmm5, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm11    # zmm11 = (zmm2 * zmm1) + zmm11
	vfmadd231ps	%zmm2, %zmm0, %zmm10    # zmm10 = (zmm0 * zmm2) + zmm10
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm24, %zmm5, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm9     # zmm9 = (zmm2 * zmm1) + zmm9
	vmovaps	832(%rdi), %zmm1
	vfmadd231ps	%zmm0, %zmm2, %zmm8     # zmm8 = (zmm2 * zmm0) + zmm8
	vmovaps	768(%rdi), %zmm0
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm31, %zmm6, %zmm2
	vfmadd231ps	%zmm0, %zmm2, %zmm20    # zmm20 = (zmm2 * zmm0) + zmm20
	vfmadd231ps	%zmm2, %zmm1, %zmm21    # zmm21 = (zmm1 * zmm2) + zmm21
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm30, %zmm6, %zmm2
	vfmadd231ps	%zmm0, %zmm2, %zmm22    # zmm22 = (zmm2 * zmm0) + zmm22
	vfmadd231ps	%zmm2, %zmm1, %zmm23    # zmm23 = (zmm1 * zmm2) + zmm23
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm29, %zmm6, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm18    # zmm18 = (zmm2 * zmm1) + zmm18
	vfmadd231ps	%zmm2, %zmm0, %zmm19    # zmm19 = (zmm0 * zmm2) + zmm19
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm28, %zmm6, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm16    # zmm16 = (zmm2 * zmm1) + zmm16
	vfmadd231ps	%zmm2, %zmm0, %zmm17    # zmm17 = (zmm0 * zmm2) + zmm17
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm27, %zmm6, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm14    # zmm14 = (zmm2 * zmm1) + zmm14
	vfmadd231ps	%zmm2, %zmm0, %zmm15    # zmm15 = (zmm0 * zmm2) + zmm15
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm26, %zmm6, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm12    # zmm12 = (zmm2 * zmm1) + zmm12
	vfmadd231ps	%zmm2, %zmm0, %zmm13    # zmm13 = (zmm0 * zmm2) + zmm13
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm25, %zmm6, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm10    # zmm10 = (zmm2 * zmm1) + zmm10
	vfmadd231ps	%zmm2, %zmm0, %zmm11    # zmm11 = (zmm0 * zmm2) + zmm11
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm24, %zmm6, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm8     # zmm8 = (zmm2 * zmm1) + zmm8
	vfmadd231ps	%zmm0, %zmm2, %zmm9     # zmm9 = (zmm2 * zmm0) + zmm9
	vmovaps	896(%rdi), %zmm0
	vmovaps	960(%rdi), %zmm1
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm31, %zmm7, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm21    # zmm21 = (zmm2 * zmm1) + zmm21
	vfmadd231ps	%zmm2, %zmm0, %zmm20    # zmm20 = (zmm0 * zmm2) + zmm20
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm30, %zmm7, %zmm2
	vfmadd231ps	%zmm1, %zmm2, %zmm23    # zmm23 = (zmm2 * zmm1) + zmm23
	vfmadd231ps	%zmm2, %zmm0, %zmm22    # zmm22 = (zmm0 * zmm2) + zmm22
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm29, %zmm7, %zmm2
	vfmadd231ps	%zmm0, %zmm2, %zmm19    # zmm19 = (zmm2 * zmm0) + zmm19
	vfmadd231ps	%zmm2, %zmm1, %zmm18    # zmm18 = (zmm1 * zmm2) + zmm18
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm28, %zmm7, %zmm2
	vfmadd231ps	%zmm0, %zmm2, %zmm17    # zmm17 = (zmm2 * zmm0) + zmm17
	vfmadd231ps	%zmm2, %zmm1, %zmm16    # zmm16 = (zmm1 * zmm2) + zmm16
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm27, %zmm7, %zmm2
	vfmadd231ps	%zmm0, %zmm2, %zmm15    # zmm15 = (zmm2 * zmm0) + zmm15
	vfmadd231ps	%zmm2, %zmm1, %zmm14    # zmm14 = (zmm1 * zmm2) + zmm14
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm26, %zmm7, %zmm2
	vfmadd231ps	%zmm0, %zmm2, %zmm13    # zmm13 = (zmm2 * zmm0) + zmm13
	vfmadd231ps	%zmm2, %zmm1, %zmm12    # zmm12 = (zmm1 * zmm2) + zmm12
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm25, %zmm7, %zmm2
	vfmadd231ps	%zmm0, %zmm2, %zmm11    # zmm11 = (zmm2 * zmm0) + zmm11
	vfmadd231ps	%zmm2, %zmm1, %zmm10    # zmm10 = (zmm1 * zmm2) + zmm10
	vpxor	%xmm2, %xmm2, %xmm2
	vpermps	%zmm24, %zmm7, %zmm2
	vfmadd231ps	%zmm0, %zmm2, %zmm9     # zmm9 = (zmm2 * zmm0) + zmm9
	vfmadd231ps	%zmm1, %zmm2, %zmm8     # zmm8 = (zmm2 * zmm1) + zmm8
	addq	$8, %rax
	addq	$32, %r12
	addq	$8192, %r11                     # imm = 0x2000
.LBB0_11:                               #   Parent Loop BB0_1 Depth=1
                                        #     Parent Loop BB0_3 Depth=2
                                        # =>    This Loop Header: Depth=3
                                        #         Child Loop BB0_14 Depth 4
                                        #         Child Loop BB0_17 Depth 4
	cmpq	$255, %rax
	jg	.LBB0_19
# %bb.12:                               #   in Loop: Header=BB0_11 Depth=3
	movq	%rsp, %r9
	addq	$-256, %r9
	andq	$-32, %r9
	movq	%r9, %rsp
	movq	%rsp, %rdi
	addq	$-1024, %rdi                    # imm = 0xFC00
	andq	$-128, %rdi
	movq	%rdi, %rsp
	movq	%r12, %rdx
	movq	%r9, %rsi
	xorl	%ecx, %ecx
	cmpq	$7, %rcx
	jg	.LBB0_15
	.p2align	4
.LBB0_14:                               #   Parent Loop BB0_1 Depth=1
                                        #     Parent Loop BB0_3 Depth=2
                                        #       Parent Loop BB0_11 Depth=3
                                        # =>      This Inner Loop Header: Depth=4
	vmovups	(%rdx), %ymm24
	vmovaps	%ymm24, (%rsi)
	incq	%rcx
	addq	$32, %rsi
	addq	$1024, %rdx                     # imm = 0x400
	cmpq	$7, %rcx
	jle	.LBB0_14
.LBB0_15:                               #   in Loop: Header=BB0_11 Depth=3
	vmovaps	224(%r9), %ymm24
	vmovaps	192(%r9), %ymm25
	vmovaps	160(%r9), %ymm26
	vmovaps	128(%r9), %ymm27
	vmovaps	(%r9), %ymm31
	vmovaps	32(%r9), %ymm30
	vmovaps	64(%r9), %ymm29
	vmovaps	96(%r9), %ymm28
	xorl	%ecx, %ecx
	xorl	%edx, %edx
	cmpq	$7, %rdx
	jg	.LBB0_18
	.p2align	4
.LBB0_17:                               #   Parent Loop BB0_1 Depth=1
                                        #     Parent Loop BB0_3 Depth=2
                                        #       Parent Loop BB0_11 Depth=3
                                        # =>      This Inner Loop Header: Depth=4
	vmovups	(%r11,%rcx,8), %zmm0
	vmovups	64(%r11,%rcx,8), %zmm1
	vmovaps	%zmm1, 64(%rdi,%rcx)
	vmovaps	%zmm0, (%rdi,%rcx)
	incq	%rdx
	subq	$-128, %rcx
	cmpq	$7, %rdx
	jle	.LBB0_17
	jmp	.LBB0_18
	.p2align	4
.LBB0_19:                               #   in Loop: Header=BB0_3 Depth=2
	vmovaps	%zmm20, (%r15)
	vmovaps	%zmm21, 64(%r15)
	vmovaps	%zmm22, 128(%r15)
	vmovaps	%zmm23, 192(%r15)
	vmovaps	%zmm19, 256(%r15)
	vmovaps	%zmm18, 320(%r15)
	vmovaps	%zmm17, 384(%r15)
	vmovaps	%zmm16, 448(%r15)
	vmovaps	%zmm15, 512(%r15)
	vmovaps	%zmm14, 576(%r15)
	vmovaps	%zmm13, 640(%r15)
	vmovaps	%zmm12, 704(%r15)
	vmovaps	%zmm11, 768(%r15)
	vmovaps	%zmm10, 832(%r15)
	vmovaps	%zmm9, 896(%r15)
	vmovaps	%zmm8, 960(%r15)
	xorl	%eax, %eax
	xorl	%ecx, %ecx
	movq	120(%rbx), %r11                 # 8-byte Reload
	cmpq	$7, %rcx
	jg	.LBB0_22
	.p2align	4
.LBB0_21:                               #   Parent Loop BB0_1 Depth=1
                                        #     Parent Loop BB0_3 Depth=2
                                        # =>    This Inner Loop Header: Depth=3
	vmovaps	(%r15,%rax), %zmm0
	vmovaps	64(%r15,%rax), %zmm1
	vmovups	%zmm1, 64(%r13,%rax,8)
	vmovups	%zmm0, (%r13,%rax,8)
	incq	%rcx
	subq	$-128, %rax
	cmpq	$7, %rcx
	jle	.LBB0_21
.LBB0_22:                               #   in Loop: Header=BB0_3 Depth=2
	movq	96(%rbp), %rax
	vmovups	(%rax,%r8,4), %zmm8
	vmovups	64(%rax,%r8,4), %zmm9
	xorl	%eax, %eax
	xorl	%ecx, %ecx
	cmpq	$7, %rcx
	jg	.LBB0_25
	.p2align	4
.LBB0_24:                               #   Parent Loop BB0_1 Depth=1
                                        #     Parent Loop BB0_3 Depth=2
                                        # =>    This Inner Loop Header: Depth=3
	vmovups	(%r13,%rax,8), %zmm0
	vmovups	64(%r13,%rax,8), %zmm1
	vmovaps	%zmm1, 64(%r14,%rax)
	vmovaps	%zmm0, (%r14,%rax)
	incq	%rcx
	subq	$-128, %rax
	cmpq	$7, %rcx
	jle	.LBB0_24
.LBB0_25:                               #   in Loop: Header=BB0_3 Depth=2
	vaddps	(%r14), %zmm8, %zmm0
	vaddps	64(%r14), %zmm9, %zmm1
	vaddps	128(%r14), %zmm8, %zmm2
	vaddps	192(%r14), %zmm9, %zmm12
	vaddps	256(%r14), %zmm8, %zmm13
	vaddps	320(%r14), %zmm9, %zmm14
	vaddps	384(%r14), %zmm8, %zmm15
	vaddps	448(%r14), %zmm9, %zmm16
	vaddps	512(%r14), %zmm8, %zmm17
	vaddps	576(%r14), %zmm9, %zmm18
	vaddps	640(%r14), %zmm8, %zmm19
	vaddps	704(%r14), %zmm9, %zmm20
	vaddps	768(%r14), %zmm8, %zmm21
	vaddps	832(%r14), %zmm9, %zmm22
	vaddps	896(%r14), %zmm8, %zmm11
	vaddps	960(%r14), %zmm9, %zmm23
	vxorps	%xmm24, %xmm24, %xmm24
	vmaxps	%zmm24, %zmm1, %zmm8
	vcmpunordps	%zmm1, %zmm1, %k1
	vmovaps	%zmm1, %zmm8 {%k1}
	vmaxps	%zmm24, %zmm0, %zmm10
	vcmpunordps	%zmm0, %zmm0, %k1
	vmovaps	%zmm0, %zmm10 {%k1}
	vmaxps	%zmm24, %zmm12, %zmm9
	vcmpunordps	%zmm12, %zmm12, %k1
	vmovaps	%zmm12, %zmm9 {%k1}
	vmaxps	%zmm24, %zmm2, %zmm0
	vcmpunordps	%zmm2, %zmm2, %k1
	vmovaps	%zmm2, %zmm0 {%k1}
	vmaxps	%zmm24, %zmm14, %zmm1
	vcmpunordps	%zmm14, %zmm14, %k1
	vmovaps	%zmm14, %zmm1 {%k1}
	vmaxps	%zmm24, %zmm13, %zmm2
	vcmpunordps	%zmm13, %zmm13, %k1
	vmovaps	%zmm13, %zmm2 {%k1}
	vmaxps	%zmm24, %zmm16, %zmm12
	vcmpunordps	%zmm16, %zmm16, %k1
	vmovaps	%zmm16, %zmm12 {%k1}
	vmaxps	%zmm24, %zmm15, %zmm13
	vcmpunordps	%zmm15, %zmm15, %k1
	vmovaps	%zmm15, %zmm13 {%k1}
	vmaxps	%zmm24, %zmm18, %zmm14
	vcmpunordps	%zmm18, %zmm18, %k1
	vmovaps	%zmm18, %zmm14 {%k1}
	vmaxps	%zmm24, %zmm17, %zmm15
	vcmpunordps	%zmm17, %zmm17, %k1
	vmovaps	%zmm17, %zmm15 {%k1}
	vmaxps	%zmm24, %zmm20, %zmm16
	vcmpunordps	%zmm20, %zmm20, %k1
	vmovaps	%zmm20, %zmm16 {%k1}
	vmaxps	%zmm24, %zmm19, %zmm17
	vcmpunordps	%zmm19, %zmm19, %k1
	vmovaps	%zmm19, %zmm17 {%k1}
	vmaxps	%zmm24, %zmm22, %zmm18
	vcmpunordps	%zmm22, %zmm22, %k1
	vmovaps	%zmm22, %zmm18 {%k1}
	vmaxps	%zmm24, %zmm21, %zmm19
	vcmpunordps	%zmm21, %zmm21, %k1
	vmovaps	%zmm21, %zmm19 {%k1}
	vmaxps	%zmm24, %zmm23, %zmm20
	vcmpunordps	%zmm23, %zmm23, %k1
	vmovaps	%zmm23, %zmm20 {%k1}
	vmaxps	%zmm24, %zmm11, %zmm21
	vcmpunordps	%zmm11, %zmm11, %k1
	vmovaps	%zmm11, %zmm21 {%k1}
	vmovaps	%zmm21, 896(%r10)
	vmovaps	%zmm19, 768(%r10)
	vmovaps	%zmm17, 640(%r10)
	vmovaps	%zmm15, 512(%r10)
	vmovaps	%zmm13, 384(%r10)
	vmovaps	%zmm2, 256(%r10)
	vmovaps	%zmm0, 128(%r10)
	vmovaps	%zmm10, (%r10)
	vmovaps	%zmm20, 960(%r10)
	vmovaps	%zmm18, 832(%r10)
	vmovaps	%zmm16, 704(%r10)
	vmovaps	%zmm14, 576(%r10)
	vmovaps	%zmm12, 448(%r10)
	vmovaps	%zmm1, 320(%r10)
	vmovaps	%zmm9, 192(%r10)
	vmovaps	%zmm8, 64(%r10)
	xorl	%eax, %eax
	xorl	%ecx, %ecx
	cmpq	$7, %rcx
	jg	.LBB0_28
	.p2align	4
.LBB0_27:                               #   Parent Loop BB0_1 Depth=1
                                        #     Parent Loop BB0_3 Depth=2
                                        # =>    This Inner Loop Header: Depth=3
	vmovaps	(%r10,%rax), %zmm0
	vmovaps	64(%r10,%rax), %zmm1
	vmovups	%zmm1, 64(%r13,%rax,8)
	vmovups	%zmm0, (%r13,%rax,8)
	incq	%rcx
	subq	$-128, %rax
	cmpq	$7, %rcx
	jle	.LBB0_27
	jmp	.LBB0_28
.LBB0_30:
	movq	96(%rbx), %rax                  # 8-byte Reload
	movq	128(%rbp), %rcx
	movq	%rcx, (%rax)
	movq	136(%rbp), %rcx
	movq	%rcx, 8(%rax)
	movq	144(%rbp), %rcx
	movq	%rcx, 16(%rax)
	movq	152(%rbp), %rcx
	movq	%rcx, 24(%rax)
	movq	160(%rbp), %rcx
	movq	%rcx, 32(%rax)
	movq	168(%rbp), %rcx
	movq	%rcx, 40(%rax)
	movq	176(%rbp), %rcx
	movq	%rcx, 48(%rax)
	leaq	-40(%rbp), %rsp
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%r14
	popq	%r15
	popq	%rbp
	.cfi_def_cfa %rsp, 8
	vzeroupper
	retq
.Lfunc_end0:
	.size	relu_mm, .Lfunc_end0-relu_mm
	.cfi_endproc
                                        # -- End function
	.section	".note.GNU-stack","",@progbits
