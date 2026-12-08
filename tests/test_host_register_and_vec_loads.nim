## Tests for hippoHostRegister/Unregister, hippoLoadU64, and hippoLoadF32x4.

import
  std/math,
  hippo

proc vecLoadKernel(bytesIn: ptr uint8, floatsIn: ptr cfloat,
                   outU64: ptr uint64, outSum: ptr cfloat) {.hippoGlobal.} =
  ## Exercise hippoLoadU64 and hippoLoadF32x4 inside a device kernel.
  let idx = int(blockIdx.x * blockDim.x + threadIdx.x)
  if idx == 0:
    cast[ptr UncheckedArray[uint64]](outU64)[0] = hippoLoadU64(bytesIn)
    var x0, x1, x2, x3: cfloat
    hippoLoadF32x4(floatsIn, x0, x1, x2, x3)
    cast[ptr UncheckedArray[cfloat]](outSum)[0] = x0 + x1 + x2 + x3

proc sumRegisteredKernel(src: ptr cfloat, dst: ptr cfloat, n: cint) {.hippoGlobal.} =
  ## Copy floats from a hippoHostRegister-mapped buffer into device output.
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  if idx < n:
    cast[ptr UncheckedArray[cfloat]](dst)[idx] = cast[ptr UncheckedArray[cfloat]](src)[idx] * 2.0'f32

proc testVecLoads() =
  ## Verify hippoLoadU64 and hippoLoadF32x4 return exact values on both SIMPLE and GPU.
  var rawBytes = [0x01'u8, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF]
  var expectedU64: uint64
  copyMem(addr expectedU64, addr rawBytes[0], 8)
  var floats = [1.25'f32, -2.5'f32, 3.75'f32, 4.5'f32]

  let dBytes = hippoMalloc(sizeof(rawBytes))
  let dFloats = hippoMalloc(sizeof(floats))
  let dOutU64 = hippoMalloc(sizeof(uint64))
  let dOutSum = hippoMalloc(sizeof(cfloat))
  hippoMemcpy(dBytes.p, addr rawBytes[0], sizeof(rawBytes), HippoMemcpyHostToDevice)
  hippoMemcpy(dFloats.p, addr floats[0], sizeof(floats), HippoMemcpyHostToDevice)

  var bPtr = dBytes.p
  var fPtr = dFloats.p
  var uPtr = dOutU64.p
  var sPtr = dOutSum.p
  hippoLaunchKernel(vecLoadKernel, gridDim = newDim3(1), blockDim = newDim3(1),
                    args = hippoArgs(bPtr, fPtr, uPtr, sPtr))
  hippoSynchronize()

  var gotU64: uint64
  var gotSum: cfloat
  hippoMemcpy(addr gotU64, dOutU64.p, sizeof(uint64), HippoMemcpyDeviceToHost)
  hippoMemcpy(addr gotSum, dOutSum.p, sizeof(cfloat), HippoMemcpyDeviceToHost)
  doAssert gotU64 == expectedU64
  doAssert abs(float32(gotSum) - 7.0'f32) < 1e-5'f32

proc testHostRegister() =
  ## Verify hippoHostRegister, hippoHostGetDevicePointer, and hippoHostUnregister round-trip.
  const Count = 1024
  let sizeBytes = Count * sizeof(cfloat)
  var hostArr = newSeq[cfloat](Count)
  for i in 0 ..< Count:
    hostArr[i] = cfloat(i) * 0.5'f32

  let hostPtr = addr hostArr[0]
  hippoHostRegister(hostPtr, sizeBytes, HippoHostRegisterMapped)
  defer:
    hippoHostUnregister(hostPtr)
  let devAlias = hippoHostGetDevicePointer(hostPtr)
  doAssert devAlias != nil

  let dOut = hippoMalloc(sizeBytes)
  var srcPtr = devAlias
  var dstPtr = dOut.p
  var n = Count.cint
  hippoLaunchKernel(sumRegisteredKernel, gridDim = newDim3(4), blockDim = newDim3(256),
                    args = hippoArgs(srcPtr, dstPtr, n))
  hippoSynchronize()

  var got = newSeq[cfloat](Count)
  hippoMemcpy(addr got[0], dOut.p, sizeBytes, HippoMemcpyDeviceToHost)
  for i in 0 ..< Count:
    doAssert abs(float32(got[i]) - float32(hostArr[i]) * 2.0'f32) < 1e-5'f32

proc main() =
  ## Run vectorized load and host-register tests.
  testVecLoads()
  testHostRegister()

when isMainModule:
  main()
