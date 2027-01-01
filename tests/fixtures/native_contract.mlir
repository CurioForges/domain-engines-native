module @native_contract {
  func.func @increment(%value: i32) -> i32 {
    %one = arith.constant 1 : i32
    %result = arith.addi %value, %one : i32
    return %result : i32
  }
  func.func @double(%value: tensor<4xf32>) -> tensor<4xf32> {
    %result = arith.addf %value, %value : tensor<4xf32>
    return %result : tensor<4xf32>
  }
}
