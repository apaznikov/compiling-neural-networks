// Stage "hoisted" (after bufferization): the read and the write of the 8×32 accumulator
// inside the k loop are moved out of it, so the accumulator stays in registers while k runs.
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} attributes{sym_name = "relu_mm"} in %root
      : (!transform.any_op) -> !transform.any_op
    %h = transform.structured.hoist_redundant_vector_transfers %f : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
