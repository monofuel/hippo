import
  hippo,
  std/[unittest, strformat],
  ./utils

# Test floating point operations and precision

type ScaledFloat = distinct float32

when HippoRuntime in ["HIP", "CUDA"]:
  {.pragma: deviceOverload, inline, codegenDecl: "__device__ static inline $# $#$#".}
else:
  {.pragma: deviceOverload, inline.}

{.push stackTrace: off.}
proc `+=`(target: var ScaledFloat; value: float32) {.deviceOverload.} =
  ## Give this overload different semantics from the builtin assignment.
  target = ScaledFloat(float32(target) + 2'f32 * value)
{.pop.}

proc takeIndex(index: var int): int {.hippoDeviceInline.} =
  ## Return the current index before advancing it.
  result = index
  inc index

proc addAtIndex(values: ptr UncheckedArray[float32]; index: var int) {.hippoDeviceInline.} =
  ## Exercise the builtin inside a device helper with a side-effecting target.
  values[takeIndex(index)] += 2'f32

proc replaceThenReturn(target: var float32): float32 {.hippoDeviceInline.} =
  ## Change the target during evaluation of a compound assignment's operand.
  target = 10'f32
  3'f32

proc compoundArithmetic(output: ptr float32) {.hippoGlobal.} =
  ## Exercise numeric compound assignments and preserve a custom overload.
  let values = cast[ptr UncheckedArray[float32]](output)
  var
    index = 0
    custom = ScaledFloat(1)
    scalar = 3'f32
    wide = 10'f64
    signed = -3'i32
    unsigned = 3'u32
    aliased = 1'f32
  values[0] = 7
  addAtIndex(values, index)
  custom += 3'f32
  scalar += 1.5'f32
  scalar -= 0.5'f32
  scalar *= 3'f32
  scalar /= 2'f32
  wide += 2'f64
  wide -= 3'f64
  wide *= 2'f64
  wide /= 4'f64
  signed *= 4'i32
  unsigned *= 5'u32
  aliased += replaceThenReturn(aliased)
  values[1] = float32(index)
  values[2] = float32(custom)
  values[3] = scalar
  values[4] = float32(wide)
  values[5] = float32(signed)
  values[6] = float32(unsigned)
  values[7] = aliased

proc floatOperations(output: ptr[float32]){.hippoGlobal.} =
  ## Kernel that performs various float operations
  let outputArray = cast[ptr UncheckedArray[float32]](output)
  let tid = threadIdx.x

  # Simple arithmetic
  let base = float32(tid + 1)
  let result1 = base * 2.0f
  let result2 = result1 + 1.0f
  let result3 = result2 / 3.0f

  # Store results in sequence
  outputArray[tid * 3 + 0] = result1
  outputArray[tid * 3 + 1] = result2
  outputArray[tid * 3 + 2] = result3

proc doubleOperations(output: ptr[float64]){.hippoGlobal.} =
  ## Kernel that performs double precision operations
  let outputArray = cast[ptr UncheckedArray[float64]](output)
  let tid = threadIdx.x

  # More complex operations
  let base = float64(tid + 1)
  let result1 = sin(base)
  let result2 = cos(base)
  let result3 = result1 * result1 + result2 * result2  # Should be close to 1

  outputArray[tid * 3 + 0] = result1
  outputArray[tid * 3 + 1] = result2
  outputArray[tid * 3 + 2] = result3

suite "float precision":
  test "compound arithmetic preserves overloads, operand order, and a single target evaluation":
    var actual: array[8, float32]
    let output = hippoMalloc(sizeof(actual))
    hippoLaunchKernel(compoundArithmetic, args = hippoArgs(output.p))
    hippoSynchronize()
    hippoMemcpy(addr actual[0], output, sizeof(actual), HippoMemcpyDeviceToHost)
    check actual == [9'f32, 1, 7, 6, 4.5, -12, 15, 13]

  test "float32_operations":
    const NumThreads = 4
    const ResultsPerThread = 3
    var output = newSeq[float32](NumThreads * ResultsPerThread)

    var dev_output = hippoMalloc(sizeof(float32) * NumThreads * ResultsPerThread)

    hippoLaunchKernel(
      floatOperations,
      gridDim = newDim3(1, 1, 1),
      blockDim = newDim3(NumThreads.uint32, 1, 1),
      args = hippoArgs(dev_output.p)
    )

    hippoMemcpy(addr output[0], dev_output, sizeof(float32) * NumThreads * ResultsPerThread, HippoMemcpyDeviceToHost)

    # Verify results with tolerance
    for i in 0..<NumThreads:
      let base = float32(i + 1)
      let expected1 = base * 2.0f
      let expected2 = expected1 + 1.0f
      let expected3 = expected2 / 3.0f

      assertAlmostEqual(output[i * 3 + 0], expected1, 1e-6)
      assertAlmostEqual(output[i * 3 + 1], expected2, 1e-6)
      assertAlmostEqual(output[i * 3 + 2], expected3, 1e-6)

  test "float64_operations":
    const NumThreads = 4
    const ResultsPerThread = 3
    var output = newSeq[float64](NumThreads * ResultsPerThread)

    var dev_output = hippoMalloc(sizeof(float64) * NumThreads * ResultsPerThread)

    hippoLaunchKernel(
      doubleOperations,
      gridDim = newDim3(1, 1, 1),
      blockDim = newDim3(NumThreads.uint32, 1, 1),
      args = hippoArgs(dev_output.p)
    )

    hippoMemcpy(addr output[0], dev_output, sizeof(float64) * NumThreads * ResultsPerThread, HippoMemcpyDeviceToHost)

    # Verify trigonometric identity: sin^2(x) + cos^2(x) = 1
    for i in 0..<NumThreads:
      let base = float64(i + 1)
      let sin_val = output[i * 3 + 0]
      let cos_val = output[i * 3 + 1]
      let identity = output[i * 3 + 2]

      # Check that sin^2 + cos^2 ≈ 1
      assertAlmostEqual(identity, 1.0, 1e-10)
