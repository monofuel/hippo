import
  std/unittest,
  hippo

const
  ThreadsPerBlock = 256'u32
  SharedBytes = uint32(256 * sizeof(cfloat))
  Rounds = 3

proc dynamicSharedKernel(outs: ptr cfloat) {.hippoGlobal.} =
  ## Stage values through dynamic shared memory and write them back reversed.
  let
    smem = hippoDynamicShared(cfloat)
    outArr = cast[ptr UncheckedArray[cfloat]](outs)
    tid = int(threadIdx.x)
  smem[tid] = cfloat(tid) * 2.0'f32
  hippoSyncthreads()
  outArr[tid] = smem[int(blockDim.x) - 1 - tid]

proc sharedView(): ptr UncheckedArray[cfloat] {.hippoDeviceInline.} =
  ## Helper calls borrow the same dynamic allocation as declarations in the kernel.
  hippoDynamicShared(cfloat)

proc exchangeShared(output: ptr cfloat; seed: cfloat) {.hippoGlobal.} =
  ## Exchange two dynamic slices alongside independent static shared storage.
  var staticValues {.hippoShared.}: array[int(ThreadsPerBlock), cfloat]
  let
    first = hippoDynamicShared(cfloat)
    second = sharedView()
    bytes = hippoDynamicShared(uint8)
    lane = int(threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z))
    blockId = int(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z))
    lanes = int(blockDim.x * blockDim.y * blockDim.z)
    next = (lane + 1) mod lanes
    actual = cast[ptr UncheckedArray[cfloat]](output)
    validViews = cast[pointer](first) == cast[pointer](second) and
      cast[pointer](first) == cast[pointer](bytes) and cast[uint](first) mod 16 == 0
  for round in 0 ..< Rounds:
    staticValues[lane] = seed + cfloat(blockId * 1000 + round * 100 + lane + 500)
    first[lane] = seed + cfloat(blockId * 1000 + round * 100 + lane)
    second[lanes + lane] = cfloat(10000 + round * 100 + lane)
    hippoSyncthreads()
    let index = ((blockId * Rounds + round) * lanes + lane) * 4
    actual[index] = second[next]
    actual[index + 1] = first[lanes + next]
    actual[index + 2] = staticValues[next]
    actual[index + 3] = if validViews: 1.0'f32 else: -1.0'f32
    hippoSyncthreads()

proc checkShared(grid, blockSize: Dim3; value: cfloat) =
  ## Check block isolation, repeated views, alignment and both dynamic slices.
  let
    blocks = int(grid.x * grid.y * grid.z)
    lanes = int(blockSize.x * blockSize.y * blockSize.z)
    count = blocks * lanes * Rounds * 4
    memory = hippoMalloc(count * sizeof(cfloat))
    dynamicBytes = uint32(lanes * 2 * sizeof(cfloat))
  var
    actual = newSeq[cfloat](count)
    seed = value
  hippoMemset(memory, 0xFF, count * sizeof(cfloat))
  hippoLaunchKernel(exchangeShared, gridDim = grid, blockDim = blockSize,
    sharedMemBytes = dynamicBytes, args = hippoArgs(memory.p, seed))
  hippoMemcpy(addr actual[0], memory, count * sizeof(cfloat), HippoMemcpyDeviceToHost)
  for blockId in 0 ..< blocks:
    for round in 0 ..< Rounds:
      for lane in 0 ..< lanes:
        let
          next = (lane + 1) mod lanes
          index = ((blockId * Rounds + round) * lanes + lane) * 4
        doAssert actual[index] == seed + cfloat(blockId * 1000 + round * 100 + next)
        doAssert actual[index + 1] == cfloat(10000 + round * 100 + next)
        doAssert actual[index + 2] == seed + cfloat(blockId * 1000 + round * 100 + next + 500)
        doAssert actual[index + 3] == 1.0'f32

suite "dynamic shared memory":
  test "dynamic shared memory round trips values":
    var hostOuts = newSeq[cfloat](int(ThreadsPerBlock))
    let devOuts = hippoMalloc(int(ThreadsPerBlock) * sizeof(cfloat))

    hippoLaunchKernel(
      dynamicSharedKernel,
      gridDim = newDim3(1'u32),
      blockDim = newDim3(ThreadsPerBlock),
      sharedMemBytes = SharedBytes,
      args = hippoArgs(devOuts.p)
    )
    hippoSynchronize()
    hippoMemcpy(addr hostOuts[0], devOuts, int(ThreadsPerBlock) * sizeof(cfloat),
                HippoMemcpyDeviceToHost)

    for i in 0 ..< int(ThreadsPerBlock):
      check hostOuts[i] == cfloat(int(ThreadsPerBlock) - 1 - i) * 2.0'f32

  test "3D blocks and grids retain distinct static and dynamic storage":
    checkShared(newDim3(2, 2, 2), newDim3(2, 2, 2), 7)

  test "repeated launches may change dynamic allocation sizes and input data":
    for seed in [1.0'f32, 37.0'f32, -11.0'f32]:
      for lanes in [1, 3, 17, 32]:
        checkShared(newDim3(3), newDim3(uint32(lanes)), seed)

when HippoRuntime == "SIMPLE":
  proc dynamicFailure() {.hippoGlobal.} =
    ## Allocate dynamic storage before an intentional worker failure.
    let scratch = hippoDynamicShared(cfloat)
    scratch[int(threadIdx.x)] = 1
    hippoSyncthreads()
    raise newException(ValueError, "Intentional dynamic shared-memory failure.")

  suite "SIMPLE dynamic shared-memory lifetime":
    test "blocks progress with fewer CPU workers than logical lanes":
      for workers in [1'u, 2'u, 3'u, 4'u]:
        setThreads(workers)
        checkShared(newDim3(3), newDim3(17), cfloat(workers))

    test "missing or insufficient shared bytes fail cleanly before a healthy launch":
      let output = hippoMalloc(int(ThreadsPerBlock) * sizeof(cfloat))
      for size in [0'u32, 1'u32]:
        expect ValueError:
          hippoLaunchKernel(dynamicSharedKernel, blockDim = newDim3(ThreadsPerBlock),
            sharedMemBytes = size, args = hippoArgs(output.p))
        checkShared(newDim3(2), newDim3(17), 19)

    test "worker exceptions release dynamic allocations and permit another launch":
      for repetition in 0 ..< 3:
        expect ValueError:
          hippoLaunchKernel(dynamicFailure, gridDim = newDim3(3), blockDim = newDim3(17),
            sharedMemBytes = uint32(17 * sizeof(cfloat)), args = hippoArgs())
        checkShared(newDim3(2), newDim3(17), cfloat(repetition))
