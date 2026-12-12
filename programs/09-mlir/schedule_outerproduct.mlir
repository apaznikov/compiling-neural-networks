// Stage "outerproduct": the 8×32×8 vector.contract becomes eight vector.outerproduct ops,
// each an 8×32 block of fused multiply-adds: the register-tiled micro-kernel of chapter 8.
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} attributes{sym_name = "relu_mm"} in %root
      : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %f {
      transform.apply_patterns.vector.lower_contraction lowering_strategy = "outerproduct"
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    transform.yield
  }
}
