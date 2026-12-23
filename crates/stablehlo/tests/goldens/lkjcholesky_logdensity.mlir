module attributes {flatppl.runtime_status = 1 : i64} {
  func.func @logdensity(%arg0: tensor<f32>, %arg1: tensor<3x3xf32>) -> (tensor<f32>, tensor<i32>) {
    %1 = stablehlo.constant dense<0.0> : tensor<f32>
    %2 = stablehlo.compare LE, %arg0, %1 : (tensor<f32>, tensor<f32>) -> tensor<i1>
    %3 = stablehlo.constant dense<0> : tensor<i32>
    %4 = stablehlo.constant dense<9> : tensor<i32>
    %5 = stablehlo.select %2, %4, %3 : (tensor<i1>, tensor<i32>, tensor<i32>) -> tensor<i32>
    %10 = stablehlo.constant dense<[[false, true, true], [false, false, true], [false, false, false]]> : tensor<3x3xi1>
    %11 = stablehlo.constant dense<1.0> : tensor<f32>
    %13 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<3x3xf32>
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
    %30 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<3xf32>
    %31 = stablehlo.compare GT, %29, %30 : (tensor<3xf32>, tensor<3xf32>) -> tensor<3xi1>
    %32 = stablehlo.reduce(%31 init: %20) applies stablehlo.and across dimensions = [0] : (tensor<3xi1>, tensor<i1>) -> tensor<i1>
    %33 = stablehlo.select %10, %arg1, %13 : (tensor<3x3xi1>, tensor<3x3xf32>, tensor<3x3xf32>) -> tensor<3x3xf32>
    %34 = stablehlo.compare EQ, %33, %13 : (tensor<3x3xf32>, tensor<3x3xf32>) -> tensor<3x3xi1>
    %35 = stablehlo.reduce(%34 init: %20) applies stablehlo.and across dimensions = [0] : (tensor<3x3xi1>, tensor<i1>) -> tensor<3xi1>
    %36 = stablehlo.reduce(%35 init: %20) applies stablehlo.and across dimensions = [0] : (tensor<3xi1>, tensor<i1>) -> tensor<i1>
    %37 = stablehlo.and %22, %32 : tensor<i1>
    %38 = stablehlo.and %37, %36 : tensor<i1>
    %39 = stablehlo.select %38, %arg1, %14 : (tensor<i1>, tensor<3x3xf32>, tensor<3x3xf32>) -> tensor<3x3xf32>
    %40 = stablehlo.multiply %39, %39 : tensor<3x3xf32>
    %41 = stablehlo.reduce(%40 init: %28) applies stablehlo.add across dimensions = [1] : (tensor<3x3xf32>, tensor<f32>) -> tensor<3xf32>
    %42 = stablehlo.broadcast_in_dim %11, dims = [] : (tensor<f32>) -> tensor<3xf32>
    %43 = stablehlo.subtract %41, %42 : tensor<3xf32>
    %44 = stablehlo.abs %43 : tensor<3xf32>
    %45 = stablehlo.broadcast_in_dim %15, dims = [] : (tensor<f32>) -> tensor<3xf32>
    %46 = stablehlo.compare LE, %44, %45 : (tensor<3xf32>, tensor<3xf32>) -> tensor<3xi1>
    %47 = stablehlo.reduce(%46 init: %20) applies stablehlo.and across dimensions = [0] : (tensor<3xi1>, tensor<i1>) -> tensor<i1>
    %48 = stablehlo.and %38, %47 : tensor<i1>
    %49 = stablehlo.select %48, %39, %14 : (tensor<i1>, tensor<3x3xf32>, tensor<3x3xf32>) -> tensor<3x3xf32>
    %50 = stablehlo.select %25, %49, %26 : (tensor<3x3xi1>, tensor<3x3xf32>, tensor<3x3xf32>) -> tensor<3x3xf32>
    %51 = stablehlo.reduce(%50 init: %28) applies stablehlo.add across dimensions = [1] : (tensor<3x3xf32>, tensor<f32>) -> tensor<3xf32>
    %52 = stablehlo.select %48, %arg0, %11 : (tensor<i1>, tensor<f32>, tensor<f32>) -> tensor<f32>
    %53 = stablehlo.constant dense<2.0> : tensor<f32>
    %54 = stablehlo.multiply %53, %52 : tensor<f32>
    %55 = stablehlo.slice %51 [1:2] : (tensor<3xf32>) -> tensor<1xf32>
    %56 = stablehlo.reshape %55 : (tensor<1xf32>) -> tensor<f32>
    %57 = stablehlo.log %56 : tensor<f32>
    %58 = stablehlo.constant dense<-1.0> : tensor<f32>
    %59 = stablehlo.add %54, %58 : tensor<f32>
    %60 = stablehlo.multiply %59, %57 : tensor<f32>
    %61 = stablehlo.slice %51 [2:3] : (tensor<3xf32>) -> tensor<1xf32>
    %62 = stablehlo.reshape %61 : (tensor<1xf32>) -> tensor<f32>
    %63 = stablehlo.log %62 : tensor<f32>
    %64 = stablehlo.constant dense<-2.0> : tensor<f32>
    %65 = stablehlo.add %54, %64 : tensor<f32>
    %66 = stablehlo.multiply %65, %63 : tensor<f32>
    %67 = stablehlo.add %60, %66 : tensor<f32>
    %68 = stablehlo.add %54, %1 : tensor<f32>
    %69 = stablehlo.multiply %68, %53 : tensor<f32>
    %70 = stablehlo.constant dense<0.5> : tensor<f32>
    %71 = stablehlo.add %52, %70 : tensor<f32>
    %72 = stablehlo.multiply %53, %71 : tensor<f32>
    %73 = chlo.lgamma %71 : tensor<f32> -> tensor<f32>
    %74 = stablehlo.multiply %53, %73 : tensor<f32>
    %75 = chlo.lgamma %72 : tensor<f32> -> tensor<f32>
    %76 = stablehlo.subtract %74, %75 : tensor<f32>
    %77 = stablehlo.multiply %53, %76 : tensor<f32>
    %78 = stablehlo.multiply %59, %11 : tensor<f32>
    %79 = stablehlo.add %69, %78 : tensor<f32>
    %80 = stablehlo.add %52, %1 : tensor<f32>
    %81 = stablehlo.multiply %53, %80 : tensor<f32>
    %82 = chlo.lgamma %80 : tensor<f32> -> tensor<f32>
    %83 = stablehlo.multiply %53, %82 : tensor<f32>
    %84 = chlo.lgamma %81 : tensor<f32> -> tensor<f32>
    %85 = stablehlo.subtract %83, %84 : tensor<f32>
    %86 = stablehlo.multiply %11, %85 : tensor<f32>
    %87 = stablehlo.add %77, %86 : tensor<f32>
    %88 = stablehlo.constant dense<0.6931471805599453> : tensor<f32>
    %89 = stablehlo.multiply %79, %88 : tensor<f32>
    %90 = stablehlo.add %89, %87 : tensor<f32>
    %91 = stablehlo.negate %90 : tensor<f32>
    %92 = stablehlo.add %67, %91 : tensor<f32>
    %93 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %94 = stablehlo.select %48, %92, %93 : (tensor<i1>, tensor<f32>, tensor<f32>) -> tensor<f32>
    return %94, %5 : tensor<f32>, tensor<i32>
  }
}
