# clang -O3 (x86-64 baseline: SSE2), function saxpy of loops.c
saxpy:
	testl	%edi, %edi
	jle	.LBB0_7
	movl	%edi, %eax
	cmpl	$8, %edi
	jae	.LBB0_3
	xorl	%ecx, %ecx
	jmp	.LBB0_6
.LBB0_3:
	movl	%eax, %ecx
	andl	$2147483640, %ecx               # imm = 0x7FFFFFF8
	movaps	%xmm0, %xmm1
	shufps	$0, %xmm0, %xmm1                # xmm1 = xmm1[0,0],xmm0[0,0]
	movl	%eax, %edi
	shrl	$3, %edi
	andl	$268435455, %edi                # imm = 0xFFFFFFF
	shlq	$5, %rdi
	xorl	%r8d, %r8d
.LBB0_4:                                # =>This Inner Loop Header: Depth=1
	movups	(%rsi,%r8), %xmm2
	movups	16(%rsi,%r8), %xmm3
	movups	(%rdx,%r8), %xmm4
	movups	16(%rdx,%r8), %xmm5
	mulps	%xmm1, %xmm2
	addps	%xmm4, %xmm2
	mulps	%xmm1, %xmm3
	addps	%xmm5, %xmm3
	movups	%xmm2, (%rdx,%r8)
	movups	%xmm3, 16(%rdx,%r8)
	addq	$32, %r8
	cmpq	%r8, %rdi
	jne	.LBB0_4
	cmpq	%rax, %rcx
	je	.LBB0_7
.LBB0_6:                                # =>This Inner Loop Header: Depth=1
	movss	(%rsi,%rcx,4), %xmm1            # xmm1 = mem[0],zero,zero,zero
	mulss	%xmm0, %xmm1
	addss	(%rdx,%rcx,4), %xmm1
	movss	%xmm1, (%rdx,%rcx,4)
	incq	%rcx
	cmpq	%rcx, %rax
	jne	.LBB0_6
.LBB0_7:
	retq
