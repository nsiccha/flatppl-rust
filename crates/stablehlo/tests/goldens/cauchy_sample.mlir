module {
  func.func @sample(%key: tensor<2xui64>) -> (tensor<f32>, tensor<2xui64>) {
    %0 = stablehlo.constant dense<1.0> : tensor<f32>
    %1 = stablehlo.constant dense<0.0> : tensor<f32>
    %2, %3 = stablehlo.rng_bit_generator %key, algorithm =  THREE_FRY : (tensor<2xui64>) -> (tensor<2xui64>, tensor<ui32>)
    %4 = stablehlo.constant dense<9> : tensor<ui32>
    %5 = stablehlo.shift_right_logical %3, %4 : tensor<ui32>
    %6 = stablehlo.convert %5 : (tensor<ui32>) -> tensor<f32>
    %7 = stablehlo.constant dense<1.1920929E-7> : tensor<f32>
    %8 = stablehlo.multiply %6, %7 : tensor<f32>
    %9 = stablehlo.constant dense<0.5> : tensor<f32>
    %10 = stablehlo.compare EQ, %8, %1 : (tensor<f32>, tensor<f32>) -> tensor<i1>
    %11 = stablehlo.compare EQ, %8, %0 : (tensor<f32>, tensor<f32>) -> tensor<i1>
    %12 = stablehlo.select %10, %9, %8 : (tensor<i1>, tensor<f32>, tensor<f32>) -> tensor<f32>
    %13 = stablehlo.select %11, %9, %12 : (tensor<i1>, tensor<f32>, tensor<f32>) -> tensor<f32>
    %14 = stablehlo.compare LT, %13, %9 : (tensor<f32>, tensor<f32>) -> tensor<i1>
    %15 = stablehlo.subtract %0, %13 : tensor<f32>
    %16 = stablehlo.select %14, %13, %15 : (tensor<i1>, tensor<f32>, tensor<f32>) -> tensor<f32>
    %17 = stablehlo.constant dense<3.141592653589793> : tensor<f32>
    %18 = stablehlo.multiply %17, %16 : tensor<f32>
    %19 = stablehlo.sine %18 : tensor<f32>
    %20 = stablehlo.cosine %18 : tensor<f32>
    %21 = stablehlo.divide %20, %19 : tensor<f32>
    %22 = stablehlo.negate %21 : tensor<f32>
    %23 = stablehlo.select %14, %22, %21 : (tensor<i1>, tensor<f32>, tensor<f32>) -> tensor<f32>
    %24 = stablehlo.multiply %0, %23 : tensor<f32>
    %25 = stablehlo.add %1, %24 : tensor<f32>
    %26 = stablehlo.constant dense<0x7F800000> : tensor<f32>
    %27 = stablehlo.negate %26 : tensor<f32>
    %28 = stablehlo.select %10, %27, %25 : (tensor<i1>, tensor<f32>, tensor<f32>) -> tensor<f32>
    %29 = stablehlo.select %11, %26, %28 : (tensor<i1>, tensor<f32>, tensor<f32>) -> tensor<f32>
    return %29, %2 : tensor<f32>, tensor<2xui64>
  }
}
