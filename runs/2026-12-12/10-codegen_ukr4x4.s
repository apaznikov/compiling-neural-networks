# clang -O3 -march=native, function ukr4x4 of loops.c
ukr4x4:
	testl	%edi, %edi
	jle	.LBB2_1
	movl	%edi, %r8d
	movl	%r8d, %eax
	andl	$3, %eax
	cmpl	$4, %edi
	jae	.LBB2_4
	vxorps	%xmm0, %xmm0, %xmm0
	xorl	%edi, %edi
	vxorps	%xmm1, %xmm1, %xmm1
	jmp	.LBB2_6
.LBB2_1:
	vxorps	%xmm0, %xmm0, %xmm0
	vxorps	%xmm1, %xmm1, %xmm1
	jmp	.LBB2_9
.LBB2_4:
	andl	$2147483644, %r8d               # imm = 0x7FFFFFFC
	vxorps	%xmm0, %xmm0, %xmm0
	movl	$48, %r9d
	xorl	%edi, %edi
	vmovaps	.LCPI2_0(%rip), %ymm2           # ymm2 = [0,0,0,0,1,1,1,1]
	vxorps	%xmm1, %xmm1, %xmm1
.LBB2_5:                                # =>This Inner Loop Header: Depth=1
	vbroadcastf128	-48(%rdx,%r9), %ymm3    # ymm3 = mem[0,1,0,1]
	vmovsd	-48(%rsi,%r9), %xmm4            # xmm4 = mem[0],zero
	vmovsd	-40(%rsi,%r9), %xmm5            # xmm5 = mem[0],zero
	vmovsd	-32(%rsi,%r9), %xmm6            # xmm6 = mem[0],zero
	vmovsd	-24(%rsi,%r9), %xmm7            # xmm7 = mem[0],zero
	vpermps	%ymm4, %ymm2, %ymm4
	vfmadd213ps	%ymm0, %ymm3, %ymm4     # ymm4 = (ymm3 * ymm4) + ymm0
	vxorps	%xmm0, %xmm0, %xmm0
	vpermps	%ymm5, %ymm2, %ymm0
	vfmadd213ps	%ymm1, %ymm3, %ymm0     # ymm0 = (ymm3 * ymm0) + ymm1
	vbroadcastf128	-32(%rdx,%r9), %ymm1    # ymm1 = mem[0,1,0,1]
	vxorps	%xmm3, %xmm3, %xmm3
	vpermps	%ymm6, %ymm2, %ymm3
	vfmadd213ps	%ymm4, %ymm1, %ymm3     # ymm3 = (ymm1 * ymm3) + ymm4
	vxorps	%xmm4, %xmm4, %xmm4
	vpermps	%ymm7, %ymm2, %ymm4
	vfmadd213ps	%ymm0, %ymm1, %ymm4     # ymm4 = (ymm1 * ymm4) + ymm0
	vbroadcastf128	-16(%rdx,%r9), %ymm0    # ymm0 = mem[0,1,0,1]
	vmovsd	-16(%rsi,%r9), %xmm1            # xmm1 = mem[0],zero
	vpermps	%ymm1, %ymm2, %ymm1
	vfmadd213ps	%ymm3, %ymm0, %ymm1     # ymm1 = (ymm0 * ymm1) + ymm3
	vmovsd	-8(%rsi,%r9), %xmm3             # xmm3 = mem[0],zero
	vpermps	%ymm3, %ymm2, %ymm3
	vfmadd213ps	%ymm4, %ymm0, %ymm3     # ymm3 = (ymm0 * ymm3) + ymm4
	vbroadcastf128	(%rdx,%r9), %ymm4       # ymm4 = mem[0,1,0,1]
	vmovsd	(%rsi,%r9), %xmm0               # xmm0 = mem[0],zero
	vpermps	%ymm0, %ymm2, %ymm0
	vfmadd213ps	%ymm1, %ymm4, %ymm0     # ymm0 = (ymm4 * ymm0) + ymm1
	vmovsd	8(%rsi,%r9), %xmm1              # xmm1 = mem[0],zero
	vpermps	%ymm1, %ymm2, %ymm1
	vfmadd213ps	%ymm3, %ymm4, %ymm1     # ymm1 = (ymm4 * ymm1) + ymm3
	addq	$4, %rdi
	addq	$64, %r9
	cmpq	%rdi, %r8
	jne	.LBB2_5
.LBB2_6:
	testq	%rax, %rax
	je	.LBB2_9
	shlq	$4, %rdi
	leaq	8(%rdi,%rsi), %rsi
	addq	%rdi, %rdx
	shll	$4, %eax
	xorl	%edi, %edi
	vmovaps	.LCPI2_0(%rip), %ymm2           # ymm2 = [0,0,0,0,1,1,1,1]
.LBB2_8:                                # =>This Inner Loop Header: Depth=1
	vbroadcastf128	(%rdx,%rdi), %ymm3      # ymm3 = mem[0,1,0,1]
	vmovsd	-8(%rsi,%rdi), %xmm4            # xmm4 = mem[0],zero
	vmovsd	(%rsi,%rdi), %xmm5              # xmm5 = mem[0],zero
	vpermps	%ymm4, %ymm2, %ymm4
	vfmadd231ps	%ymm4, %ymm3, %ymm0     # ymm0 = (ymm3 * ymm4) + ymm0
	vxorps	%xmm4, %xmm4, %xmm4
	vpermps	%ymm5, %ymm2, %ymm4
	vfmadd231ps	%ymm4, %ymm3, %ymm1     # ymm1 = (ymm3 * ymm4) + ymm1
	addq	$16, %rdi
	cmpq	%rdi, %rax
	jne	.LBB2_8
.LBB2_9:
	vaddps	(%rcx), %ymm0, %ymm0
	vmovups	%ymm0, (%rcx)
	vaddps	32(%rcx), %ymm1, %ymm0
	vmovups	%ymm0, 32(%rcx)
	vzeroupper
	retq
