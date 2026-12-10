## Check RTC helper discovery against unmodified Treeform vmath.
## Add vmath's src directory with --path if it is outside Nim's package path.
## From the repo root, run in the corresponding GPU SDK environment.
##   nim cpp --cc:hipcc -d:useMalloc -d:HippoRuntime:HIP -r tests/manual_rtc_vmath.nim
##   nim cpp --cc:nvcc -d:useMalloc -d:HippoRuntime:CUDA -r tests/manual_rtc_vmath.nim

import
  std/[strutils, unittest],
  vmath,
  hippo, hippo_rtc

const
  Components = 3
  Count = 5'u32
  BlockSize = 4'u32
  Input = [3'f32, 4, 0, -2, 3, 6, 1, 1, 1, 0, 0, -8, 1, 2, 3]

proc normalizeVectors(input, output: ptr UncheckedArray[float32]; count: uint32) =
  ## Normalize values through vmath's original Vec3, constructor, and helper procs.
  let i = blockIdx.x * blockDim.x + threadIdx.x
  if i < count:
    let
      offset = i * Components
      value = normalize(vec3(input[offset], input[offset + 1], input[offset + 2]))
    output[offset] = value.x
    output[offset + 1] = value.y
    output[offset + 2] = value.z

suite "RTC calls into Treeform vmath":
  let source = hippoRtcSource(normalizeVectors)
  test "translate the imported helpers from Nim source":
    check source.sourceCode().contains("sqrtf(")
    check source.sourceCode().contains("__device__ static inline")
  when HippoRtcAvailable:
    test "normalize vectors on the GPU and compare against vmath on the host":
      let
        input = hippoMalloc(sizeof(Input))
        output = hippoMalloc(sizeof(Input))
        kernel = hippoCompileRtcKernel(source)
      defer: close(kernel)
      var
        data = Input
        actual: typeof(Input)
      hippoMemcpy(input, addr data[0], sizeof(data), HippoMemcpyHostToDevice)
      hippoLaunchRtcKernel(kernel, (cast[ptr UncheckedArray[float32]](input.p),
        cast[ptr UncheckedArray[float32]](output.p), Count),
        gridDim = newDim3((Count + BlockSize - 1) div BlockSize),
        blockDim = newDim3(BlockSize))
      hippoSynchronize()
      hippoMemcpy(addr actual[0], output, sizeof(actual), HippoMemcpyDeviceToHost)
      for i in countup(0, data.len - 1, Components):
        let expected = normalize(vec3(data[i], data[i + 1], data[i + 2]))
        check abs(actual[i] - expected.x) < 1e-6'f32
        check abs(actual[i + 1] - expected.y) < 1e-6'f32
        check abs(actual[i + 2] - expected.z) < 1e-6'f32
