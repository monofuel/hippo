import
  hippo,
  std/[unittest, strformat],
  ./utils

# Test various kernel launch parameter combinations

type KernelValue = object
  p: int32

proc writeKernelValue(output: ptr int32; value: KernelValue) {.hippoGlobal.} =
  ## Ensure an unrelated field called p stays part of its original argument.
  output[] = value.p

proc writeGlobalIndex(output: ptr[int32]){.hippoGlobal.} =
  ## Kernel that writes its global thread index
  let outputArray = cast[ptr UncheckedArray[int32]](output)
  let globalIdx = threadIdx.x + blockIdx.x * blockDim.x
  outputArray[globalIdx] = int32(globalIdx)

proc writeMixedArguments(output: ptr float32; count: uint32; scale: float32) {.hippoGlobal.} =
  ## Write a result that depends on the ordering and widths of scalar arguments.
  output[] = float32(count) * scale

proc emptyKernel() {.hippoGlobal.} =
  ## Exercise launch without a native argument address array.
  discard

suite "kernel launch params":
  test "GpuRef arguments pass their device pointer":
    let memory = hippoMalloc(sizeof(int32))
    var
      value = KernelValue(p: 42)
      actual: int32
    hippoLaunchKernel(writeKernelValue, args = hippoArgs(memory, value))
    hippoSynchronize()
    hippoMemcpy(addr actual, memory, sizeof(actual), HippoMemcpyDeviceToHost)
    check actual == 42

  test "expressions and literals are evaluated once when packed":
    let output = hippoMalloc(sizeof(float32))
    var
      calls = 0
      base = 2'u32
      actual: float32
    proc count(): uint32 =
      ## Return a computed argument and record how often the caller asks for it.
      inc calls
      base + 1
    let arguments = hippoArgs(cast[ptr float32](output.p), count(), 1.5'f32)
    base = 8
    hippoLaunchKernel(writeMixedArguments, args = arguments)
    hippoSynchronize()
    hippoMemcpy(addr actual, output, sizeof(actual), HippoMemcpyDeviceToHost)
    check calls == 1
    check actual == 4.5'f32

  test "zero arguments":
    hippoLaunchKernel(emptyKernel, args = hippoArgs())
    hippoSynchronize()

  when HippoRuntime in ["HIP", "CUDA"]:
    test "explicit native address arrays still work":
      let output = hippoMalloc(sizeof(float32))
      var
        device = output.p
        count = 2'u32
        scale = 4'f32
        actual: float32
      let arguments = [cast[ptr pointer](addr device), cast[ptr pointer](addr count),
        cast[ptr pointer](addr scale)]
      hippoLaunchKernel(writeMixedArguments, args = arguments)
      hippoSynchronize()
      hippoMemcpy(addr actual, output, sizeof(actual), HippoMemcpyDeviceToHost)
      check actual == 8'f32

  test "single_thread":
    var output = newSeq[int32](1)
    var dev_output = hippoMalloc(sizeof(int32))
    hippoLaunchKernel(
      writeGlobalIndex,
      gridDim = newDim3(1, 1, 1),
      blockDim = newDim3(1, 1, 1),
      args = hippoArgs(dev_output.p)
    )
    hippoMemcpy(addr output[0], dev_output, sizeof(int32), HippoMemcpyDeviceToHost)
    assert(output[0] == 0)

  test "single_block":
    const Threads = 8
    var output = newSeq[int32](Threads)
    var dev_output = hippoMalloc(sizeof(int32) * Threads)
    hippoLaunchKernel(
      writeGlobalIndex,
      gridDim = newDim3(1, 1, 1),
      blockDim = newDim3(Threads.uint32, 1, 1),
      args = hippoArgs(dev_output.p)
    )
    hippoMemcpy(addr output[0], dev_output, sizeof(int32) * Threads, HippoMemcpyDeviceToHost)
    for i in 0..<Threads:
      assert(output[i] == int32(i))

  test "multiple_blocks":
    const Blocks = 3
    const ThreadsPerBlock = 4
    const Total = Blocks * ThreadsPerBlock
    var output = newSeq[int32](Total)
    var dev_output = hippoMalloc(sizeof(int32) * Total)
    hippoLaunchKernel(
      writeGlobalIndex,
      gridDim = newDim3(Blocks.uint32, 1, 1),
      blockDim = newDim3(ThreadsPerBlock.uint32, 1, 1),
      args = hippoArgs(dev_output.p)
    )
    hippoMemcpy(addr output[0], dev_output, sizeof(int32) * Total, HippoMemcpyDeviceToHost)
    for i in 0..<Total:
      assert(output[i] == int32(i), fmt"Index {i}: expected {i}, got {output[i]}")
