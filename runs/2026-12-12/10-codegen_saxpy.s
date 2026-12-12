# clang -O3 -march=native, function saxpy of loops.c
saxpy:
	testl	%edi, %edi
	jle	.LBB0_7
	movl	%edi, %eax
	cmpl	$32, %edi
	jae	.LBB0_3
	xorl	%ecx, %ecx
	jmp	.LBB0_6
.LBB0_3:
	movl	%eax, %ecx
	andl	$2147483616, %ecx               # imm = 0x7FFFFFE0
	vbroadcastss	%xmm0, %ymm1
	movl	%eax, %edi
	shrl	$5, %edi
	andl	$67108863, %edi                 # imm = 0x3FFFFFF
	shlq	$7, %rdi
	xorl	%r8d, %r8d
.LBB0_4:                                # =>This Inner Loop Header: Depth=1
	vmovups	(%rsi,%r8), %ymm2
	vmovups	32(%rsi,%r8), %ymm3
	vmovups	64(%rsi,%r8), %ymm4
	vmovups	96(%rsi,%r8), %ymm5
	vfmadd213ps	(%rdx,%r8), %ymm1, %ymm2 # ymm2 = (ymm1 * ymm2) + mem
	vfmadd213ps	32(%rdx,%r8), %ymm1, %ymm3 # ymm3 = (ymm1 * ymm3) + mem
	vfmadd213ps	64(%rdx,%r8), %ymm1, %ymm4 # ymm4 = (ymm1 * ymm4) + mem
	vfmadd213ps	96(%rdx,%r8), %ymm1, %ymm5 # ymm5 = (ymm1 * ymm5) + mem
	vmovups	%ymm2, (%rdx,%r8)
	vmovups	%ymm3, 32(%rdx,%r8)
	vmovups	%ymm4, 64(%rdx,%r8)
	vmovups	%ymm5, 96(%rdx,%r8)
	subq	$-128, %r8
	cmpq	%r8, %rdi
	jne	.LBB0_4
	cmpq	%rax, %rcx
	je	.LBB0_7
.LBB0_6:                                # =>This Inner Loop Header: Depth=1
	vmovss	(%rsi,%rcx,4), %xmm1            # xmm1 = mem[0],zero,zero,zero
	vfmadd213ss	(%rdx,%rcx,4), %xmm0, %xmm1 # xmm1 = (xmm0 * xmm1) + mem
	vmovss	%xmm1, (%rdx,%rcx,4)
	incq	%rcx
	cmpq	%rcx, %rax
	jne	.LBB0_6
.LBB0_7:
	vzeroupper
	retq
