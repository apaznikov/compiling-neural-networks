// The harness for kernel.mlir: pipeline.py appends it to the kernel to make a program
// for mlir-runner. @main builds the inputs, times REPS calls of @relu_mm with rtclock and
// prints the elapsed seconds, then a checksum (the sum of every element of C).

func.func private @rtclock() -> f64

// value(i, j) = ((i * p + j * q) mod m) * scale + shift, written by linalg.index
func.func @init(%t: tensor<256x256xf32>, %p: index, %q: index, %m: index, %scale: f32, %shift: f32) -> tensor<256x256xf32> {
  %r = linalg.generic {indexing_maps = [affine_map<(i, j) -> (i, j)>], iterator_types = ["parallel", "parallel"]}
      outs(%t : tensor<256x256xf32>) {
    ^bb0(%o: f32):
      %i = linalg.index 0 : index
      %j = linalg.index 1 : index
      %a = arith.muli %i, %p : index
      %b = arith.muli %j, %q : index
      %c = arith.addi %a, %b : index
      %d = arith.remui %c, %m : index
      %e = arith.index_cast %d : index to i32
      %f = arith.sitofp %e : i32 to f32
      %g = arith.mulf %f, %scale : f32
      %h = arith.addf %g, %shift : f32
      linalg.yield %h : f32
  } -> tensor<256x256xf32>
  return %r : tensor<256x256xf32>
}

func.func @main() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %c5 = arith.constant 5 : index
  %c7 = arith.constant 7 : index
  %reps = arith.constant 20 : index
  %q4 = arith.constant 0.25 : f32
  %m75 = arith.constant -0.75 : f32
  %m50 = arith.constant -0.5 : f32
  %e = tensor.empty() : tensor<256x256xf32>
  // A(i, k) = ((i + 2k) mod 7) / 4 - 0.75;  B(k, j) = ((3k + j) mod 5) / 4 - 0.5
  %A = func.call @init(%e, %c1, %c2, %c7, %q4, %m75) : (tensor<256x256xf32>, index, index, index, f32, f32) -> tensor<256x256xf32>
  %B = func.call @init(%e, %c3, %c1, %c5, %q4, %m50) : (tensor<256x256xf32>, index, index, index, f32, f32) -> tensor<256x256xf32>
  // bias(j) = (j mod 3) / 10 - 0.1
  %eb = tensor.empty() : tensor<256xf32>
  %bias = linalg.generic {indexing_maps = [affine_map<(j) -> (j)>], iterator_types = ["parallel"]}
      outs(%eb : tensor<256xf32>) {
    ^bb0(%o: f32):
      %j = linalg.index 0 : index
      %d = arith.remui %j, %c3 : index
      %i = arith.index_cast %d : index to i32
      %f = arith.sitofp %i : i32 to f32
      %t = arith.constant 0.1 : f32
      %g = arith.mulf %f, %t : f32
      %h = arith.subf %g, %t : f32
      linalg.yield %h : f32
  } -> tensor<256xf32>
  %C0 = tensor.empty() : tensor<256x256xf32>
  %t0 = func.call @rtclock() : () -> f64
  %C = scf.for %it = %c0 to %reps step %c1 iter_args(%c = %C0) -> (tensor<256x256xf32>) {
    %r = func.call @relu_mm(%A, %B, %bias, %c) : (tensor<256x256xf32>, tensor<256x256xf32>, tensor<256xf32>, tensor<256x256xf32>) -> tensor<256x256xf32>
    scf.yield %r : tensor<256x256xf32>
  }
  %t1 = func.call @rtclock() : () -> f64
  %dt = arith.subf %t1, %t0 : f64
  %zero = arith.constant 0.0 : f32
  %s0 = tensor.empty() : tensor<f32>
  %s1 = linalg.fill ins(%zero : f32) outs(%s0 : tensor<f32>) -> tensor<f32>
  %sum = linalg.reduce ins(%C : tensor<256x256xf32>) outs(%s1 : tensor<f32>) dimensions = [0, 1]
    (%x: f32, %acc: f32) {
      %y = arith.addf %x, %acc : f32
      linalg.yield %y : f32
    }
  %v = tensor.extract %sum[] : tensor<f32>
  // printed: the seconds for all REPS calls, then the checksum
  vector.print %dt : f64
  vector.print %v : f32
  return
}
