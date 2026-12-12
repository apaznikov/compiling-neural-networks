# clang -O3 -march=native -ffast-math, function dot of loops.c
dot:
	testl	%edi, %edi
	jle	.LBB1_1
	movl	%edi, %eax
	cmpl	$32, %edi
	jae	.LBB1_4
	vxorps	%xmm0, %xmm0, %xmm0
	xorl	%ecx, %ecx
	jmp	.LBB1_7
.LBB1_1:
	vxorps	%xmm0, %xmm0, %xmm0
	retq
.LBB1_4:
	movl	%eax, %ecx
	andl	$2147483616, %ecx               # imm = 0x7FFFFFE0
	movl	%eax, %edi
	shrl	$5, %edi
	andl	$67108863, %edi                 # imm = 0x3FFFFFF
	shlq	$7, %rdi
	vxorps	%xmm0, %xmm0, %xmm0
	xorl	%r8d, %r8d
	vxorps	%xmm1, %xmm1, %xmm1
	vxorps	%xmm2, %xmm2, %xmm2
	vxorps	%xmm3, %xmm3, %xmm3
.LBB1_5:                                # =>This Inner Loop Header: Depth=1
	vmovups	(%rdx,%r8), %ymm4
	vmovups	32(%rdx,%r8), %ymm5
	vmovups	64(%rdx,%r8), %ymm6
	vmovups	96(%rdx,%r8), %ymm7
	vfmadd231ps	(%rsi,%r8), %ymm4, %ymm0 # ymm0 = (ymm4 * mem) + ymm0
	vfmadd231ps	32(%rsi,%r8), %ymm5, %ymm1 # ymm1 = (ymm5 * mem) + ymm1
	vfmadd231ps	64(%rsi,%r8), %ymm6, %ymm2 # ymm2 = (ymm6 * mem) + ymm2
	vfmadd231ps	96(%rsi,%r8), %ymm7, %ymm3 # ymm3 = (ymm7 * mem) + ymm3
	subq	$-128, %r8
	cmpq	%r8, %rdi
	jne	.LBB1_5
	vaddps	%ymm0, %ymm1, %ymm0
	vaddps	%ymm2, %ymm3, %ymm1
	vaddps	%ymm0, %ymm1, %ymm0
	vextractf128	$1, %ymm0, %xmm1
	vaddps	%xmm1, %xmm0, %xmm0
	vshufpd	$1, %xmm0, %xmm0, %xmm1         # xmm1 = xmm0[1,0]
	vaddps	%xmm1, %xmm0, %xmm0
	vmovshdup	%xmm0, %xmm1            # xmm1 = xmm0[1,1,3,3]
	vaddss	%xmm1, %xmm0, %xmm0
	cmpq	%rax, %rcx
	je	.LBB1_8
.LBB1_7:                                # =>This Inner Loop Header: Depth=1
	vmovss	(%rdx,%rcx,4), %xmm1            # xmm1 = mem[0],zero,zero,zero
	vfmadd231ss	(%rsi,%rcx,4), %xmm1, %xmm0 # xmm0 = (xmm1 * mem) + xmm0
	incq	%rcx
	cmpq	%rcx, %rax
	jne	.LBB1_7
.LBB1_8:
	vzeroupper
	retq
