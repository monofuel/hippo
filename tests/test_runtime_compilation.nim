import
  std/[strutils, unittest],
  hippo, hippo_rtc

proc rtcScale(data: ptr UncheckedArray[float32]; count, factor: uint32) =
  ## Exercise the typed frontend on hosts without a runtime compiler.
  let i = blockIdx.x * blockDim.x + threadIdx.x
  if i < count:
    data[i] = data[i] * float32(factor)

suite "Shady-style runtime compilation":
  test "translate a Nim proc and leave the named specialization for runtime":
    let source = hippoRtcSource(rtcScale, factor).sourceCode()
    check source.contains("float* arg0, unsigned int arg1)")
    check source.contains("constexpr unsigned int arg2 = HIPPO_RTC_SPEC_0;")
    check source.contains("(blockIdx.x * blockDim.x)")
    check source.contains("static_cast<float>(arg2)")

  test "reject Nim-managed arguments and unknown specialization names":
    proc managed(values: seq[float32]) =
      ## Provide an argument whose host representation cannot cross the device ABI.
      discard
    check not compiles(hippoRtcSource(managed))
    check not compiles(hippoRtcSource(rtcScale, unknownParameter))

  when HippoRtcAvailable:
    proc reduce(input, output: ptr UncheckedArray[float32]; count, tileSize: uint32) =
      ## Reduce a tile into one value using a runtime-specialized shared array.
      let
        scratch = hippoRtcShared[float32](tileSize)
        lane = threadIdx.x
        i = blockIdx.x * tileSize + lane
      if i < count:
        scratch[lane] = input[i]
      else:
        scratch[lane] = 0'f32
      hippoSyncthreads()
      var stride = tileSize div 2
      while stride > 0:
        if lane < stride:
          scratch[lane] = scratch[lane] + scratch[lane + stride]
        hippoSyncthreads()
        stride = stride div 2
      if lane == 0:
        output[blockIdx.x] = scratch[0]

    test "compile two tile sizes and reuse each module on an ordinary Hippo stream":
      const count = 95'u32
      let
        source = hippoRtcSource(reduce, tileSize)
        input = hippoMalloc(count.int * sizeof(float32))
        output = hippoMalloc(3 * sizeof(float32))
        stream = hippoStreamCreate()
      defer: hippoStreamDestroy(stream)
      var values: array[count.int, float32]
      expect HippoRtcError:
        discard hippoCompileRtcKernel(source)
      for tileSize in [32'u32, 64'u32]:
        let
          kernel = hippoCompileRtcKernel(source, [tileSize])
          blocks = (count + tileSize - 1) div tileSize
        defer: close(kernel)
        for pass in 1 .. 2:
          for i in 0 ..< values.len:
            values[i] = float32(i * pass)
          var sums: array[3, float32]
          hippoMemcpyAsync(input.p, addr values[0], sizeof(values), HippoMemcpyHostToDevice, stream)
          hippoLaunchRtcKernel(kernel, (cast[ptr UncheckedArray[float32]](input.p),
            cast[ptr UncheckedArray[float32]](output.p), count),
            gridDim = newDim3(blocks), blockDim = newDim3(tileSize), stream = stream)
          hippoMemcpyAsync(addr sums[0], output.p, sizeof(sums), HippoMemcpyDeviceToHost, stream)
          if pass == 2:
            close(kernel)
          else:
            hippoStreamSynchronize(stream)
          for blk in 0 ..< blocks.int:
            var expected = 0'f32
            for i in blk * tileSize.int ..< min((blk + 1) * tileSize.int, values.len):
              expected += values[i]
            check sums[blk] == expected

    test "surface the device compiler log for an invalid specialization":
      let source = hippoRtcSource(reduce, tileSize)
      try:
        close(hippoCompileRtcKernel(source, [0'u32]))
        check false
      except HippoRtcError as err:
        check err.msg.contains("RTC shared array length must be positive")
