// Stage "tiled": tile the epilogue (bias + relu) of @relu_mm into 8×32 tiles and fuse the
// matmul and the fill into the same loop nest, so each tile of C is computed and finished
// in one place; then tile the fused matmul's reduction dimension k by 8.
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} attributes{sym_name = "relu_mm"} in %root
      : (!transform.any_op) -> !transform.any_op
    %epi = transform.structured.match ops{["linalg.generic"]} in %f : (!transform.any_op) -> !transform.any_op
    %tiled, %loops:2 = transform.structured.fuse %epi tile_sizes [8, 32] interchange [0, 1]
      : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    %mm = transform.structured.match ops{["linalg.matmul"]} in %f : (!transform.any_op) -> !transform.any_op
    %mmk, %kloop = transform.structured.tile_using_for %mm tile_sizes [0, 0, 8]
      : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
}
