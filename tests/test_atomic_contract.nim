import
  std/[unittest, algorithm, monotimes, times],
  hippo

const
  Lanes = 32
  Blocks = 8
  Threads = Lanes * Blocks
  TicketsPerThread = 4
  Tickets = Threads * TicketsPerThread
  PayloadSize = 16
  PublicationTimeoutMs = 5000

proc atomicValues(signedData: ptr int32; unsignedData: ptr uint32; floatData: ptr cfloat) {.hippoGlobal.} =
  ## Record old values on every integer operation, including wraparound and failed CAS.
  let
    s = cast[ptr UncheckedArray[int32]](signedData)
    u = cast[ptr UncheckedArray[uint32]](unsignedData)
    f = cast[ptr UncheckedArray[cfloat]](floatData)
  s[1] = hippoAtomicAdd(addr s[0], 1'i32)
  s[2] = hippoAtomicSub(addr s[0], 1'i32)
  s[3] = hippoAtomicExch(addr s[0], -9'i32)
  s[4] = hippoAtomicCAS(addr s[0], -8'i32, 99'i32)
  s[5] = hippoAtomicCAS(addr s[0], -9'i32, -3'i32)
  s[6] = hippoAtomicMin(addr s[0], -8'i32)
  s[7] = hippoAtomicMin(addr s[0], -2'i32)
  s[8] = hippoAtomicMax(addr s[0], -1'i32)
  s[9] = hippoAtomicMax(addr s[0], -6'i32)
  s[10] = hippoAtomicAnd(addr s[0], 15'i32)
  s[11] = hippoAtomicOr(addr s[0], 16'i32)
  s[12] = hippoAtomicXor(addr s[0], 3'i32)
  u[1] = hippoAtomicAdd(addr u[0], 1'u32)
  u[2] = hippoAtomicSub(addr u[0], 1'u32)
  u[3] = hippoAtomicExch(addr u[0], 0x80000000'u32)
  u[4] = hippoAtomicCAS(addr u[0], 0'u32, 99'u32)
  u[5] = hippoAtomicCAS(addr u[0], 0x80000000'u32, 3'u32)
  u[6] = hippoAtomicMin(addr u[0], 2'u32)
  u[7] = hippoAtomicMin(addr u[0], 5'u32)
  u[8] = hippoAtomicMax(addr u[0], 9'u32)
  u[9] = hippoAtomicMax(addr u[0], 1'u32)
  u[10] = hippoAtomicAnd(addr u[0], 10'u32)
  u[11] = hippoAtomicOr(addr u[0], 3'u32)
  u[12] = hippoAtomicXor(addr u[0], 5'u32)
  f[1] = hippoAtomicAdd(addr f[0], 0.25'f32)
  f[2] = hippoAtomicAdd(addr f[0], -0.5'f32)

proc atomicTickets(integer: ptr uint32; fractional: ptr cfloat;
                   integerTickets: ptr uint32; floatTickets: ptr cfloat) {.hippoGlobal.} =
  ## Contended updates must return a distinct old value to every logical thread.
  let
    index = int(blockIdx.x * blockDim.x + threadIdx.x)
    integers = cast[ptr UncheckedArray[uint32]](integerTickets)
    floats = cast[ptr UncheckedArray[cfloat]](floatTickets)
  for ticket in 0 ..< TicketsPerThread:
    integers[index * TicketsPerThread + ticket] = hippoAtomicAdd(integer, 1'u32)
    floats[index * TicketsPerThread + ticket] = hippoAtomicAdd(fractional, 0.5'f32)

proc atomicWinners(targets: ptr uint32; casOutput, exchangeOutput: ptr uint32) {.hippoGlobal.} =
  ## Check old-value returns during contended CAS, exchange, minimum and maximum updates.
  let
    index = int(blockIdx.x * blockDim.x + threadIdx.x)
    values = cast[ptr UncheckedArray[uint32]](targets)
    casValues = cast[ptr UncheckedArray[uint32]](casOutput)
    exchanged = cast[ptr UncheckedArray[uint32]](exchangeOutput)
  casValues[index] = hippoAtomicCAS(addr values[0], 0'u32, uint32(index + 1))
  casValues[Threads + index] = hippoAtomicMin(addr values[2], uint32(index + 1))
  casValues[Threads * 2 + index] = hippoAtomicMax(addr values[3], uint32(index + 1))
  exchanged[index] = hippoAtomicExch(addr values[1], uint32(index + 1))

suite "atomic return values and contention":
  test "signed and unsigned operations return old values and wrap at 32 bits":
    var
      signedValues: array[13, int32]
      unsignedValues: array[13, uint32]
      floatValues = [-1.5'f32, 0.0'f32, 0.0'f32]
    signedValues[0] = high(int32)
    unsignedValues[0] = high(uint32)
    let
      signedMemory = hippoMalloc(sizeof(signedValues))
      unsignedMemory = hippoMalloc(sizeof(unsignedValues))
      floatMemory = hippoMalloc(sizeof(floatValues))
    hippoMemcpy(signedMemory, addr signedValues[0], sizeof(signedValues), HippoMemcpyHostToDevice)
    hippoMemcpy(unsignedMemory, addr unsignedValues[0], sizeof(unsignedValues), HippoMemcpyHostToDevice)
    hippoMemcpy(floatMemory, addr floatValues[0], sizeof(floatValues), HippoMemcpyHostToDevice)
    hippoLaunchKernel(atomicValues, args = hippoArgs(signedMemory.p, unsignedMemory.p, floatMemory.p))
    hippoMemcpy(addr signedValues[0], signedMemory, sizeof(signedValues), HippoMemcpyDeviceToHost)
    hippoMemcpy(addr unsignedValues[0], unsignedMemory, sizeof(unsignedValues), HippoMemcpyDeviceToHost)
    hippoMemcpy(addr floatValues[0], floatMemory, sizeof(floatValues), HippoMemcpyDeviceToHost)
    check signedValues == [28'i32, high(int32), low(int32), high(int32), -9, -9, -3, -8, -8, -1, -1, 15, 31]
    check unsignedValues == [14'u32, high(uint32), 0, high(uint32), 0x80000000'u32,
      0x80000000'u32, 3, 2, 2, 9, 9, 8, 11]
    check floatValues == [-1.75'f32, -1.5'f32, -1.25'f32]

  test "contended integer and fractional adds return every ticket exactly once":
    const InitialInteger = high(uint32) - 1000'u32
    var
      integer = InitialInteger
      fractional = 0.25'f32
      integers, expected: array[Tickets, uint32]
      floats: array[Tickets, cfloat]
    let
      integerMemory = hippoMalloc(sizeof(integer))
      fractionalMemory = hippoMalloc(sizeof(fractional))
      integerTickets = hippoMalloc(sizeof(integers))
      floatTickets = hippoMalloc(sizeof(floats))
    hippoMemcpy(integerMemory, addr integer, sizeof(integer), HippoMemcpyHostToDevice)
    hippoMemcpy(fractionalMemory, addr fractional, sizeof(fractional), HippoMemcpyHostToDevice)
    hippoLaunchKernel(atomicTickets, gridDim = newDim3(Blocks), blockDim = newDim3(Lanes),
      args = hippoArgs(integerMemory.p, fractionalMemory.p, integerTickets.p, floatTickets.p))
    hippoMemcpy(addr integers[0], integerTickets, sizeof(integers), HippoMemcpyDeviceToHost)
    hippoMemcpy(addr floats[0], floatTickets, sizeof(floats), HippoMemcpyDeviceToHost)
    hippoMemcpy(addr integer, integerMemory, sizeof(integer), HippoMemcpyDeviceToHost)
    hippoMemcpy(addr fractional, fractionalMemory, sizeof(fractional), HippoMemcpyDeviceToHost)
    for index in 0 ..< Tickets:
      expected[index] = InitialInteger + uint32(index)
    integers.sort()
    expected.sort()
    floats.sort()
    check integers == expected
    for index in 0 ..< Tickets:
      check floats[index] == 0.25'f32 + cfloat(index) * 0.5'f32
    check integer == InitialInteger + uint32(Tickets)
    check fractional == 0.25'f32 + cfloat(Tickets) * 0.5'f32

  test "contended CAS exchange min and max preserve update contracts":
    var
      targets = [0'u32, 0'u32, uint32(Threads + 1), 0'u32]
      casValues: array[Threads * 3, uint32]
      exchanged: array[Threads + 1, uint32]
    let
      targetMemory = hippoMalloc(sizeof(targets))
      casMemory = hippoMalloc(sizeof(casValues))
      exchangeMemory = hippoMalloc(Threads * sizeof(uint32))
    hippoMemcpy(targetMemory, addr targets[0], sizeof(targets), HippoMemcpyHostToDevice)
    hippoLaunchKernel(atomicWinners, gridDim = newDim3(Blocks), blockDim = newDim3(Lanes),
      args = hippoArgs(targetMemory.p, casMemory.p, exchangeMemory.p))
    hippoMemcpy(addr targets[0], targetMemory, sizeof(targets), HippoMemcpyDeviceToHost)
    hippoMemcpy(addr casValues[0], casMemory, sizeof(casValues), HippoMemcpyDeviceToHost)
    hippoMemcpy(addr exchanged[0], exchangeMemory, Threads * sizeof(uint32), HippoMemcpyDeviceToHost)
    var winners = 0
    for index in 0 ..< Threads:
      let value = casValues[index]
      if value == 0:
        inc winners
      else:
        check value == targets[0]
      # Each proposed value is unique, so its operation cannot observe itself as old.
      check casValues[Threads + index] != uint32(index + 1)
      check casValues[Threads + index] in 1'u32 .. uint32(Threads + 1)
      check casValues[Threads * 2 + index] != uint32(index + 1)
      check casValues[Threads * 2 + index] <= uint32(Threads)
    check winners == 1
    check targets[0] in 1'u32 .. uint32(Threads)
    check targets[2] == 1'u32
    check targets[3] == uint32(Threads)
    exchanged[Threads] = targets[1]
    exchanged.sort()
    for index, value in exchanged:
      check value == uint32(index)

when HippoRuntime == "SIMPLE":
  proc publish(payload, ready, output: ptr int32; seed: int32) {.hippoGlobal.} =
    ## Publish ordinary writes from one block to another using a fenced atomic flag.
    let
      source = cast[ptr UncheckedArray[int32]](payload)
      destination = cast[ptr UncheckedArray[int32]](output)
    if blockIdx.x == 0:
      for index in 0 ..< PayloadSize:
        source[index] = seed * int32(index) + 7
      hippoThreadfence()
      discard hippoAtomicExch(ready, 1'i32)
    else:
      let start = getMonoTime()
      while hippoAtomicCAS(ready, 1'i32, 1'i32) != 1'i32:
        if (getMonoTime() - start).inMilliseconds > PublicationTimeoutMs:
          raise newException(ValueError, "SIMPLE atomic publication did not complete.")
      hippoThreadfence()
      for index in 0 ..< PayloadSize:
        destination[index] = source[index]

  suite "SIMPLE fenced publication":
    test "payloads cross blocks with one or several CPU workers":
      let
        payload = hippoMalloc(PayloadSize * sizeof(int32))
        ready = hippoMalloc(sizeof(int32))
        output = hippoMalloc(PayloadSize * sizeof(int32))
      var actual: array[PayloadSize, int32]
      for workers in [1'u, 2'u, 4'u]:
        setThreads(workers)
        for value in [3'i32, 5'i32, 17'i32]:
          var seed = value
          hippoMemset(ready, 0, sizeof(int32))
          hippoLaunchKernel(publish, gridDim = newDim3(2),
            args = hippoArgs(payload.p, ready.p, output.p, seed))
          hippoMemcpy(addr actual[0], output, sizeof(actual), HippoMemcpyDeviceToHost)
          for index in 0 ..< PayloadSize:
            check actual[index] == seed * int32(index) + 7
