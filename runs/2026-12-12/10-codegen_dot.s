# clang -O3 -march=native, function dot of loops.c
dot:
	testl	%edi, %edi
	jle	.LBB1_1
	movl	%edi, %r8d
	movl	%r8d, %eax
	andl	$7, %eax
	cmpl	$8, %edi
	jae	.LBB1_8
	vxorps	%xmm0, %xmm0, %xmm0
	xorl	%ecx, %ecx
	jmp	.LBB1_4
.LBB1_1:
	vxorps	%xmm0, %xmm0, %xmm0
	retq
.LBB1_8:
	andl	$2147483640, %r8d               # imm = 0x7FFFFFF8
	vxorps	%xmm0, %xmm0, %xmm0
	xorl	%ecx, %ecx
.LBB1_9:                                # =>This Inner Loop Header: Depth=1
	vmovss	(%rsi,%rcx,4), %xmm1            # xmm1 = mem[0],zero,zero,zero
	vfmadd132ss	(%rdx,%rcx,4), %xmm0, %xmm1 # xmm1 = (xmm1 * mem) + xmm0
	vmovss	4(%rsi,%rcx,4), %xmm0           # xmm0 = mem[0],zero,zero,zero
	vfmadd231ss	4(%rdx,%rcx,4), %xmm0, %xmm1 # xmm1 = (xmm0 * mem) + xmm1
	vmovss	8(%rsi,%rcx,4), %xmm0           # xmm0 = mem[0],zero,zero,zero
	vfmadd132ss	8(%rdx,%rcx,4), %xmm1, %xmm0 # xmm0 = (xmm0 * mem) + xmm1
	vmovss	12(%rsi,%rcx,4), %xmm1          # xmm1 = mem[0],zero,zero,zero
	vfmadd132ss	12(%rdx,%rcx,4), %xmm0, %xmm1 # xmm1 = (xmm1 * mem) + xmm0
	vmovss	16(%rsi,%rcx,4), %xmm0          # xmm0 = mem[0],zero,zero,zero
	vfmadd132ss	16(%rdx,%rcx,4), %xmm1, %xmm0 # xmm0 = (xmm0 * mem) + xmm1
	vmovss	20(%rsi,%rcx,4), %xmm1          # xmm1 = mem[0],zero,zero,zero
	vfmadd132ss	20(%rdx,%rcx,4), %xmm0, %xmm1 # xmm1 = (xmm1 * mem) + xmm0
	vmovss	24(%rsi,%rcx,4), %xmm2          # xmm2 = mem[0],zero,zero,zero
	vfmadd132ss	24(%rdx,%rcx,4), %xmm1, %xmm2 # xmm2 = (xmm2 * mem) + xmm1
	vmovss	28(%rsi,%rcx,4), %xmm0          # xmm0 = mem[0],zero,zero,zero
	vfmadd132ss	28(%rdx,%rcx,4), %xmm2, %xmm0 # xmm0 = (xmm0 * mem) + xmm2
	addq	$8, %rcx
	cmpq	%rcx, %r8
	jne	.LBB1_9
.LBB1_4:
	testq	%rax, %rax
	je	.LBB1_7
	leaq	(%rdx,%rcx,4), %rdx
	leaq	(%rsi,%rcx,4), %rcx
	xorl	%esi, %esi
.LBB1_6:                                # =>This Inner Loop Header: Depth=1
	vmovss	(%rcx,%rsi,4), %xmm1            # xmm1 = mem[0],zero,zero,zero
	vfmadd231ss	(%rdx,%rsi,4), %xmm1, %xmm0 # xmm0 = (xmm1 * mem) + xmm0
	incq	%rsi
	cmpq	%rsi, %rax
	jne	.LBB1_6
.LBB1_7:
	retq
