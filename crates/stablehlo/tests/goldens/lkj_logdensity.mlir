module attributes {flatppl.runtime_status = 1 : i64} {
  func.func @logdensity(%arg0: tensor<f32>, %arg1: tensor<3x3xf32>) -> (tensor<f32>, tensor<i32>) {
    %1 = stablehlo.constant dense<0.0> : tensor<f32>
    %2 = stablehlo.compare LE, %arg0, %1 : (tensor<f32>, tensor<f32>) -> tensor<i1>
    %3 = stablehlo.constant dense<0> : tensor<i32>
    %4 = stablehlo.constant dense<9> : tensor<i32>
    %5 = stablehlo.select %2, %4, %3 : (tensor<i1>, tensor<i32>, tensor<i32>) -> tensor<i32>
    %11 = stablehlo.constant dense<1.0> : tensor<f32>
    %14 = stablehlo.constant dense<"0x0000803F0000000000000000000000000000803F0000000000000000000000000000803F"> : tensor<3x3xf32>
    %15 = stablehlo.constant dense<0.00000286102294921875> : tensor<f32>
    %16 = stablehlo.constant dense<"0x1800803F"> : tensor<f32>
    %17 = stablehlo.abs %arg1 : tensor<3x3xf32>
    %18 = stablehlo.broadcast_in_dim %16, dims = [] : (tensor<f32>) -> tensor<3x3xf32>
    %19 = stablehlo.compare LE, %17, %18 : (tensor<3x3xf32>, tensor<3x3xf32>) -> tensor<3x3xi1>
    %20 = stablehlo.constant dense<true> : tensor<i1>
    %21 = stablehlo.reduce(%19 init: %20) applies stablehlo.and across dimensions = [0] : (tensor<3x3xi1>, tensor<i1>) -> tensor<3xi1>
    %22 = stablehlo.reduce(%21 init: %20) applies stablehlo.and across dimensions = [0] : (tensor<3xi1>, tensor<i1>) -> tensor<i1>
    %23 = stablehlo.iota dim = 0 : tensor<3x3xf32>
    %24 = stablehlo.iota dim = 1 : tensor<3x3xf32>
    %25 = stablehlo.compare EQ, %23, %24 : (tensor<3x3xf32>, tensor<3x3xf32>) -> tensor<3x3xi1>
    %26 = stablehlo.constant dense<0.0> : tensor<3x3xf32>
    %27 = stablehlo.select %25, %arg1, %26 : (tensor<3x3xi1>, tensor<3x3xf32>, tensor<3x3xf32>) -> tensor<3x3xf32>
    %28 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %29 = stablehlo.reduce(%27 init: %28) applies stablehlo.add across dimensions = [1] : (tensor<3x3xf32>, tensor<f32>) -> tensor<3xf32>
    %30 = stablehlo.broadcast_in_dim %11, dims = [] : (tensor<f32>) -> tensor<3xf32>
    %31 = stablehlo.subtract %29, %30 : tensor<3xf32>
    %32 = stablehlo.abs %31 : tensor<3xf32>
    %33 = stablehlo.broadcast_in_dim %15, dims = [] : (tensor<f32>) -> tensor<3xf32>
    %34 = stablehlo.compare LE, %32, %33 : (tensor<3xf32>, tensor<3xf32>) -> tensor<3xi1>
    %35 = stablehlo.reduce(%34 init: %20) applies stablehlo.and across dimensions = [0] : (tensor<3xi1>, tensor<i1>) -> tensor<i1>
    %36 = stablehlo.transpose %arg1, dims = [1, 0] : (tensor<3x3xf32>) -> tensor<3x3xf32>
    %37 = stablehlo.subtract %arg1, %36 : tensor<3x3xf32>
    %38 = stablehlo.abs %37 : tensor<3x3xf32>
    %39 = stablehlo.broadcast_in_dim %15, dims = [] : (tensor<f32>) -> tensor<3x3xf32>
    %40 = stablehlo.compare LE, %38, %39 : (tensor<3x3xf32>, tensor<3x3xf32>) -> tensor<3x3xi1>
    %41 = stablehlo.reduce(%40 init: %20) applies stablehlo.and across dimensions = [0] : (tensor<3x3xi1>, tensor<i1>) -> tensor<3xi1>
    %42 = stablehlo.reduce(%41 init: %20) applies stablehlo.and across dimensions = [0] : (tensor<3xi1>, tensor<i1>) -> tensor<i1>
    %43 = stablehlo.and %22, %35 : tensor<i1>
    %44 = stablehlo.and %43, %42 : tensor<i1>
    %45 = stablehlo.select %44, %arg1, %14 : (tensor<i1>, tensor<3x3xf32>, tensor<3x3xf32>) -> tensor<3x3xf32>
    %46 = stablehlo.cholesky %45, lower = true : tensor<3x3xf32>
    %47 = stablehlo.select %25, %46, %26 : (tensor<3x3xi1>, tensor<3x3xf32>, tensor<3x3xf32>) -> tensor<3x3xf32>
    %48 = stablehlo.reduce(%47 init: %28) applies stablehlo.add across dimensions = [1] : (tensor<3x3xf32>, tensor<f32>) -> tensor<3xf32>
    %49 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<3xf32>
    %50 = stablehlo.compare GT, %48, %49 : (tensor<3xf32>, tensor<3xf32>) -> tensor<3xi1>
    %51 = stablehlo.constant dense<0x7F800000> : tensor<f32>
    %52 = stablehlo.broadcast_in_dim %51, dims = [] : (tensor<f32>) -> tensor<3xf32>
    %53 = stablehlo.compare LT, %48, %52 : (tensor<3xf32>, tensor<3xf32>) -> tensor<3xi1>
    %54 = stablehlo.and %50, %53 : tensor<3xi1>
    %55 = stablehlo.reduce(%54 init: %20) applies stablehlo.and across dimensions = [0] : (tensor<3xi1>, tensor<i1>) -> tensor<i1>
    %56 = stablehlo.and %44, %55 : tensor<i1>
    %57 = stablehlo.select %56, %46, %14 : (tensor<i1>, tensor<3x3xf32>, tensor<3x3xf32>) -> tensor<3x3xf32>
    %58 = stablehlo.select %25, %57, %26 : (tensor<3x3xi1>, tensor<3x3xf32>, tensor<3x3xf32>) -> tensor<3x3xf32>
    %59 = stablehlo.reduce(%58 init: %28) applies stablehlo.add across dimensions = [1] : (tensor<3x3xf32>, tensor<f32>) -> tensor<3xf32>
    %60 = stablehlo.log %59 : tensor<3xf32>
    %61 = stablehlo.reduce(%60 init: %28) applies stablehlo.add across dimensions = [0] : (tensor<3xf32>, tensor<f32>) -> tensor<f32>
    %62 = stablehlo.constant dense<2.0> : tensor<f32>
    %63 = stablehlo.multiply %62, %61 : tensor<f32>
    %64 = stablehlo.select %56, %arg0, %11 : (tensor<i1>, tensor<f32>, tensor<f32>) -> tensor<f32>
    %65 = stablehlo.subtract %64, %11 : tensor<f32>
    %66 = stablehlo.multiply %65, %63 : tensor<f32>
    %67 = stablehlo.multiply %62, %64 : tensor<f32>
    %68 = stablehlo.add %67, %1 : tensor<f32>
    %69 = stablehlo.multiply %68, %62 : tensor<f32>
    %70 = stablehlo.constant dense<0.5> : tensor<f32>
    %71 = stablehlo.add %64, %70 : tensor<f32>
    %72 = stablehlo.multiply %62, %71 : tensor<f32>
    %73 = chlo.lgamma %71 : tensor<f32> -> tensor<f32>
    %74 = stablehlo.multiply %62, %73 : tensor<f32>
    %75 = chlo.lgamma %72 : tensor<f32> -> tensor<f32>
    %76 = stablehlo.subtract %74, %75 : tensor<f32>
    %77 = stablehlo.multiply %62, %76 : tensor<f32>
    %78 = stablehlo.constant dense<-1.0> : tensor<f32>
    %79 = stablehlo.add %67, %78 : tensor<f32>
    %80 = stablehlo.multiply %79, %11 : tensor<f32>
    %81 = stablehlo.add %69, %80 : tensor<f32>
    %82 = stablehlo.add %64, %1 : tensor<f32>
    %83 = stablehlo.multiply %62, %82 : tensor<f32>
    %84 = chlo.lgamma %82 : tensor<f32> -> tensor<f32>
    %85 = stablehlo.multiply %62, %84 : tensor<f32>
    %86 = chlo.lgamma %83 : tensor<f32> -> tensor<f32>
    %87 = stablehlo.subtract %85, %86 : tensor<f32>
    %88 = stablehlo.multiply %11, %87 : tensor<f32>
    %89 = stablehlo.add %77, %88 : tensor<f32>
    %90 = stablehlo.constant dense<0.6931471805599453> : tensor<f32>
    %91 = stablehlo.multiply %81, %90 : tensor<f32>
    %92 = stablehlo.add %91, %89 : tensor<f32>
    %93 = stablehlo.negate %92 : tensor<f32>
    %94 = stablehlo.add %66, %93 : tensor<f32>
    %95 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %96 = stablehlo.select %56, %94, %95 : (tensor<i1>, tensor<f32>, tensor<f32>) -> tensor<f32>
    return %96, %5 : tensor<f32>, tensor<i32>
  }
}
