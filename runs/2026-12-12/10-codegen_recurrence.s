# clang -O3 -march=native, function recurrence of loops.c
recurrence:
	cmpl	$2, %edi
	jl	.LBB3_8
	movl	%edi, %r8d
	vmovss	(%rsi), %xmm1                   # xmm1 = mem[0],zero,zero,zero
	leaq	-1(%r8), %rdi
	addq	$-2, %r8
	movl	%edi, %eax
	andl	$7, %eax
	movl	$1, %ecx
	cmpq	$7, %r8
	jb	.LBB3_5
	andq	$-8, %rdi
	xorl	%ecx, %ecx
.LBB3_3:                                # =>This Inner Loop Header: Depth=1
	vfmadd213ss	4(%rdx,%rcx,4), %xmm0, %xmm1 # xmm1 = (xmm0 * xmm1) + mem
	vmovss	%xmm1, 4(%rsi,%rcx,4)
	vfmadd213ss	8(%rdx,%rcx,4), %xmm0, %xmm1 # xmm1 = (xmm0 * xmm1) + mem
	vmovss	%xmm1, 8(%rsi,%rcx,4)
	vfmadd213ss	12(%rdx,%rcx,4), %xmm0, %xmm1 # xmm1 = (xmm0 * xmm1) + mem
	vmovss	%xmm1, 12(%rsi,%rcx,4)
	vfmadd213ss	16(%rdx,%rcx,4), %xmm0, %xmm1 # xmm1 = (xmm0 * xmm1) + mem
	vmovss	%xmm1, 16(%rsi,%rcx,4)
	vfmadd213ss	20(%rdx,%rcx,4), %xmm0, %xmm1 # xmm1 = (xmm0 * xmm1) + mem
	vmovss	%xmm1, 20(%rsi,%rcx,4)
	vfmadd213ss	24(%rdx,%rcx,4), %xmm0, %xmm1 # xmm1 = (xmm0 * xmm1) + mem
	vmovss	%xmm1, 24(%rsi,%rcx,4)
	vfmadd213ss	28(%rdx,%rcx,4), %xmm0, %xmm1 # xmm1 = (xmm0 * xmm1) + mem
	vmovss	%xmm1, 28(%rsi,%rcx,4)
	vfmadd213ss	32(%rdx,%rcx,4), %xmm0, %xmm1 # xmm1 = (xmm0 * xmm1) + mem
	vmovss	%xmm1, 32(%rsi,%rcx,4)
	addq	$8, %rcx
	cmpq	%rcx, %rdi
	jne	.LBB3_3
	incq	%rcx
.LBB3_5:
	testq	%rax, %rax
	je	.LBB3_8
	leaq	(%rdx,%rcx,4), %rdx
	leaq	(%rsi,%rcx,4), %rcx
	xorl	%esi, %esi
.LBB3_7:                                # =>This Inner Loop Header: Depth=1
	vfmadd213ss	(%rdx,%rsi,4), %xmm0, %xmm1 # xmm1 = (xmm0 * xmm1) + mem
	vmovss	%xmm1, (%rcx,%rsi,4)
	incq	%rsi
	cmpq	%rsi, %rax
	jne	.LBB3_7
.LBB3_8:
	retq
