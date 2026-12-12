// relu(A·B + b) on 256×256 float32 tensors, written in linalg on tensors: the kernel
// every pipeline in pipeline.py lowers. main.mlir is the harness that calls it.

func.func @relu_mm(%A: tensor<256x256xf32>, %B: tensor<256x256xf32>, %bias: tensor<256xf32>,
                   %C: tensor<256x256xf32>) -> tensor<256x256xf32> {
  %zero = arith.constant 0.0 : f32
  %acc = linalg.fill ins(%zero : f32) outs(%C : tensor<256x256xf32>) -> tensor<256x256xf32>
  %mm = linalg.matmul ins(%A, %B : tensor<256x256xf32>, tensor<256x256xf32>)
                      outs(%acc : tensor<256x256xf32>) -> tensor<256x256xf32>
  // the epilogue, in place on the matmul result: add the bias of column j, then relu
  %r = linalg.generic {indexing_maps = [affine_map<(i, j) -> (j)>, affine_map<(i, j) -> (i, j)>],
                       iterator_types = ["parallel", "parallel"]}
      ins(%bias : tensor<256xf32>) outs(%mm : tensor<256x256xf32>) {
    ^bb0(%b: f32, %x: f32):
      %s = arith.addf %x, %b : f32
      %y = arith.maximumf %s, %zero : f32
      linalg.yield %y : f32
  } -> tensor<256x256xf32>
  return %r : tensor<256x256xf32>
}
