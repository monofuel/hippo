import
  std/[strformat, os, macros]

include ./gpu_macros

# supported runtimes: HIP, HIP_CPU, CUDA, and SIMPLE
const HippoRuntime* {.strdefine.} = "HIP"

# supported platforms: amd, nvidia (auto-detected if not specified)
const HippoPlatform* {.strdefine.} = ""

{.warning: "DEBUG: Using Hippo Runtime: " & HippoRuntime.}
echo &"DEBUG: Using Hippo Runtime: {HippoRuntime}"

when not defined(Nimdoc) and ((defined(c) or defined(js)) and HippoRuntime != "SIMPLE"):
  {.error: "The HIP, CUDA and HIP_CPU backends require compiling with cpp".}

## Nim Library to enable writing CUDA and HIP kernels in Nim
## All cuda and hip structures and functions are re-exported and can be used
##
## - There are 3 sets of function prefixes.
## - `hippo*` prefixed functions are friendly nim interfaces for either HIP or CUDA
##   - This is the recommended way to use this library, as it is the most nim-like
##   - These functions check for errors and raise them as exceptions
## - `hip*` prefixed functions are the raw HIP C++ functions
## - `cuda*` prefixed functions are the raw CUDA C functions


# -------------------
# Compiler Specifics
# this section is for special cases to add libraries or change includes depending on what compiler and settings are being used.

proc getHipPlatform(): string =
  ## getHipPlatform is a compile time specific function, and gets the target platform for hipcc.
  ## NVCC and HIPCC (when building for nvidia) require that we pass compiler args in -Xcompiler="".
  ## hipcc uses HIP_PLATFORM to determine amd / nvidia.
  ## hipcc defaults to amd if amdclang++ or hip clang is found.
  ## https://github.com/ROCm/llvm-project/blob/00fdfae9aeef14c905550601c2218a6b5962f48c/amd/hipcc/bin/hipvars.pm#L131

  # chipStar's wrapper requires this target even if ROCm is also installed.
  if getEnv("HIP_PLATFORM") == "spirv":
    return "spirv"

  # First check if amdclang++ is available on PATH
  try:
    let whichOutput = staticExec("which amdclang++")
    if whichOutput.len > 0:
      result = "amd"
      return
  except:
    discard

  # Fallback to existing logic
  let
    clangPath = getEnv("HIP_CLANG_PATH", "") / "clang++"
    amdClangPath = "/opt/rocm/bin/amdclang++"
    defaultPlatform = if (fileExists(clangPath) or fileExists(amdClangPath)): "amd" else: "nvidia"
    hipPlatform = getEnv("HIP_PLATFORM", defaultPlatform)
  result = hipPlatform

const HipPlatform* = if HippoPlatform.len > 0: HippoPlatform else: getHipPlatform()
  ## Resolved HIP target platform, including automatic detection.

# HippoRuntime can be set to "HIP", "HIP_CPU", or "CUDA"
# HIP hipcc will auto detect the runtime of the build system
# HIP_CPU will use the HIP-CPU runtime header
# CUDA will use nvcc

if HippoRuntime == "HIP":
  echo &"DEBUG: Using HIP Platform: {HipPlatform}"

const hippoSrcPath = currentSourcePath().parentDir()
{.passC: "-I" & hippoSrcPath.}
when HippoRuntime == "HIP":
  const hipIncludePath = getEnv("HIP_PATH", "/opt/rocm") / "include"
  {.passC: "-I" & hipIncludePath.}

when HippoRuntime == "HIP_CPU":
  # Intel TBB is required for HIP-CPU
  when defined(linux):
    {.passL: "-ltbb".}
  elif defined(windows):
    # using msys2 pacman -S mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-tbb
    {.passL: "-ltbb12".}
  # I forgot when I had to use stdc++? maybe it's needed?
  # {.passL: "-lstdc++".}

  # hip.nim expects hip/hip_runtime.h to be in the include path
  # for HIP-CPU, we want to dynamically set the include path
  # the include path is in this library, but it needs to be imported into the user's project
  const
    hipIncludePath = staticExec("pwd") & "/../HIP-CPU/include"
  {.passC: "-I" & hipIncludePath.}
  {.define: HIP_CPU_RUNTIME.}
  echo "DEBUG: Using HIP CPU runtime"
  include hip
elif HippoRuntime == "CUDA":
  # nvcc loads the CUDA runtime header automatically
  echo "DEBUG: Using CUDA runtime"
  include cuda
elif HippoRuntime == "SIMPLE":
  echo "DEBUG: Using SIMPLE runtime"
  include simple
else:
  echo "DEBUG: Using HIP runtime"
  when HipPlatform == "nvidia":
    {.define: HIP_NVIDIA_RUNTIME.}
  elif HipPlatform == "spirv":
    {.define: HIP_SPIRV_RUNTIME.}
  include hip

# -------------------
# Hippo Templates
# nim wrappers around hip and cuda functions.
# these hippo* functions need to be nim-friendly and warp around the raw hip and cuda functions.

type
  GpuMemory* = object ## Wrapper around gpu memory for automatic cleanup
    p*: pointer
  GpuRef* = ref GpuMemory

template hippoMalloc*(size: int): GpuRef =
  ## Allocate memory on the GPU and return a GpuRef object.
  ## GpuMemory is a wrapper around Gpu allocated pointers.
  ## It will automatically free the memory when it goes out of scope.
  var g = GpuRef()
  when HippoRuntime == "CUDA":
    handleError(cudaMalloc(addr g.p, size.csize_t))
  elif HippoRuntime == "SIMPLE":
    simpleMalloc(addr g.p, size)
  else:
    handleError(hipMalloc(addr g.p, size.csize_t))
  g

template hippoMemcpy*(dst: pointer, src: pointer, size: int, kind: HippoMemcpyKind) =
  ## host -> host memory copy
  ## hippoMemcpy is broken out as 4 separate templates to make it easier to work with GpuRef objects
  ## Copy memory from `src` to `dst`. direction of device and host is determined by `kind`.
  when HippoRuntime == "CUDA":
    handleError(cudaMemcpy(dst, src, size.csize_t, kind))
  elif HippoRuntime == "SIMPLE":
    simpleMemcpy(dst, src, size, kind)
  else:
    handleError(hipMemcpy(dst, src, size.csize_t, kind))

template hippoMemcpy*(dst: pointer, src: GpuRef, size: int, kind: HippoMemcpyKind) =
  ## host -> device memory copy
  ## Copy memory from `src` to `dst`. direction of device and host is determined by `kind`.
  when HippoRuntime == "CUDA":
    handleError(cudaMemcpy(dst, src.p, size.csize_t, kind))
  elif HippoRuntime == "SIMPLE":
    simpleMemcpy(dst, src.p, size, kind)
  else:
    handleError(hipMemcpy(dst, src.p, size.csize_t, kind))

template hippoMemcpy*(dst: GpuRef, src: pointer, size: int, kind: HippoMemcpyKind) =
  ## device -> host memory copy
  ## Copy memory from `src` to `dst`. direction of device and host is determined by `kind`.
  when HippoRuntime == "CUDA":
    handleError(cudaMemcpy(dst.p, src, size.csize_t, kind))
  elif HippoRuntime == "SIMPLE":
    simpleMemcpy(dst.p, src, size, kind)
  else:
    handleError(hipMemcpy(dst.p, src, size.csize_t, kind))

template hippoMemcpy*(dst: GpuRef, src: GpuRef, size: int, kind: HippoMemcpyKind) =
  ## device -> device memory copy
  ## Copy memory from `src` to `dst`. direction of device and host is determined by `kind`.
  when HippoRuntime == "CUDA":
    handleError(cudaMemcpy(dst.p, src.p, size.csize_t, kind))
  elif HippoRuntime == "SIMPLE":
    simpleMemcpy(dst.p, src.p, size, kind)
  else:
    handleError(hipMemcpy(dst.p, src.p, size.csize_t, kind))

template hippoMemcpyToSymbol*(symbol: untyped, src: pointer, size: int,
                              offset: int = 0,
                              kind: HippoMemcpyKind = HippoMemcpyHostToDevice) =
  ## Copy data from host to a device symbol (eg: __constant__ storage).
  when HippoRuntime == "CUDA":
    handleError(cudaMemcpyToSymbol(symbol, src, size.csize_t, offset.csize_t, kind))
  elif HippoRuntime == "SIMPLE":
    copyMem(addr symbol, src, size)
  else:
    handleError(hipMemcpyToSymbol(hipSymbol(symbol), src, size.csize_t, offset.csize_t, kind))

template hippoFree*(p: pointer) =
  ## Free memory on the GPU
  when HippoRuntime == "CUDA":
    handleError(cudaFree(p))
  elif HippoRuntime == "SIMPLE":
    simpleFree(p)
  else:
    handleError(hipFree(p))

# TODO maybe this should be called hippoDeviceSynchronize to be more consistent?
template hippoSynchronize*() =
  ## Synchronize the device
  when HippoRuntime == "CUDA":
    handleError(cudaDeviceSynchronize())
  elif HippoRuntime == "SIMPLE":
    # in cpu mode, kernels are performed syncronously
    discard
  else:
    handleError(hipDeviceSynchronize())

# Stream Management
template hippoStreamCreate*(): HippoStream =
  ## Create a new stream
  var stream: HippoStream
  when HippoRuntime == "CUDA":
    handleError(cudaStreamCreate(addr stream))
  elif HippoRuntime == "SIMPLE":
    stream = nil
  else:
    handleError(hipStreamCreate(addr stream))
  stream

template hippoStreamDestroy*(stream: HippoStream) =
  ## Destroy a stream
  when HippoRuntime == "CUDA":
    handleError(cudaStreamDestroy(stream))
  elif HippoRuntime == "SIMPLE":
    discard
  else:
    handleError(hipStreamDestroy(stream))

template hippoStreamSynchronize*(stream: HippoStream) =
  ## Synchronize a specific stream
  when HippoRuntime == "CUDA":
    handleError(cudaStreamSynchronize(stream))
  elif HippoRuntime == "SIMPLE":
    discard
  else:
    handleError(hipStreamSynchronize(stream))

template hippoStreamWaitEvent*(stream: HippoStream; event: pointer; flags: uint32 = 0'u32) =
  ## Block stream work until an event is recorded and completed.
  when HippoRuntime == "CUDA":
    handleError(cudaStreamWaitEvent(stream, cast[cudaEvent_t](event), flags))
  elif HippoRuntime == "SIMPLE":
    discard
  else:
    handleError(hipStreamWaitEvent(stream, cast[hipEvent_t](event), flags))

# HIP Graph Capture (HIP-only: types hipGraph_t, hipGraphExec_t, hipStreamCaptureMode are not in CUDA/SIMPLE)
when HippoRuntime == "HIP" or HippoRuntime == "HIP_CPU":
  template hippoStreamBeginCapture*(stream: HippoStream;
      mode: hipStreamCaptureMode = hipStreamCaptureModeGlobal) =
    handleError(hipStreamBeginCapture(stream, mode))

  template hippoStreamEndCapture*(stream: HippoStream): hipGraph_t =
    var graph: hipGraph_t
    handleError(hipStreamEndCapture(stream, addr graph))
    graph

  template hippoGraphInstantiate*(graph: hipGraph_t): hipGraphExec_t =
    var exec: hipGraphExec_t
    handleError(hipGraphInstantiate(addr exec, graph))
    exec

  template hippoGraphLaunch*(exec: hipGraphExec_t; stream: HippoStream) =
    handleError(hipGraphLaunch(exec, stream))

  template hippoGraphDestroy*(graph: hipGraph_t) =
    handleError(hipGraphDestroy(graph))

  template hippoGraphExecDestroy*(exec: hipGraphExec_t) =
    handleError(hipGraphExecDestroy(exec))

# Async Memory Operations
template hippoMemcpyAsync*(dst: pointer, src: pointer, size: int, kind: HippoMemcpyKind, stream: HippoStream) =
  ## Asynchronous memory copy on a stream
  when HippoRuntime == "CUDA":
    handleError(cudaMemcpyAsync(dst, src, size.csize_t, kind, stream))
  elif HippoRuntime == "SIMPLE":
    hippoMemcpy(dst, src, size, kind)
  else:
    handleError(hipMemcpyAsync(dst, src, size.csize_t, kind, stream))

template hippoMemset*(dst: pointer, value: cint, size: int) =
  ## Fill `size` bytes of device memory at `dst` with the byte `value`.
  when HippoRuntime == "CUDA":
    handleError(cudaMemset(dst, value, size.csize_t))
  elif HippoRuntime == "SIMPLE":
    simpleMemset(dst, value, size)
  else:
    handleError(hipMemset(dst, value, size.csize_t))

template hippoMemset*(dst: GpuRef, value: cint, size: int) =
  ## Fill `size` bytes of the device allocation `dst` with the byte `value`.
  when HippoRuntime == "CUDA":
    handleError(cudaMemset(dst.p, value, size.csize_t))
  elif HippoRuntime == "SIMPLE":
    simpleMemset(dst.p, value, size)
  else:
    handleError(hipMemset(dst.p, value, size.csize_t))

template hippoMemsetAsync*(dst: pointer, value: cint, size: int, stream: HippoStream) =
  ## Asynchronously fill `size` bytes of device memory at `dst` on a stream.
  when HippoRuntime == "CUDA":
    handleError(cudaMemsetAsync(dst, value, size.csize_t, stream))
  elif HippoRuntime == "SIMPLE":
    simpleMemset(dst, value, size)
  else:
    handleError(hipMemsetAsync(dst, value, size.csize_t, stream))

template hippoMemsetAsync*(dst: GpuRef, value: cint, size: int, stream: HippoStream) =
  ## Asynchronously fill `size` bytes of the device allocation `dst` on a stream.
  when HippoRuntime == "CUDA":
    handleError(cudaMemsetAsync(dst.p, value, size.csize_t, stream))
  elif HippoRuntime == "SIMPLE":
    simpleMemset(dst.p, value, size)
  else:
    handleError(hipMemsetAsync(dst.p, value, size.csize_t, stream))

# Atomics
template hippoThreadfence*() =
  ## Order device memory accesses before and after the fence across all blocks.
  ## It does not make other threads wait.
  when HippoRuntime == "CUDA":
    cudaThreadfence()
  elif HippoRuntime == "HIP" or HippoRuntime == "HIP_CPU":
    hipThreadfence()
  else:
    simpleThreadfence()

template hippoAtomicAdd*(address: ptr[int32]; val: int32): int32 =
  ## Atomically add and return the previous value.
  when HippoRuntime == "CUDA":
    cudaAtomicAdd(address, val)
  elif HippoRuntime == "HIP" or HippoRuntime == "HIP_CPU":
    hipAtomicAdd(address, val)
  else:
    simpleAtomicAdd(address, val)

template hippoAtomicAdd*(address: ptr[uint32]; val: uint32): uint32 =
  ## Atomically add and return the previous value.
  when HippoRuntime == "CUDA":
    cudaAtomicAdd(address, val)
  elif HippoRuntime == "HIP" or HippoRuntime == "HIP_CPU":
    hipAtomicAdd(address, val)
  else:
    simpleAtomicAdd(address, val)

template hippoAtomicAdd*(address: ptr[float32]; val: float32): float32 =
  ## Atomically add a float32 and return the previous value.
  when HippoRuntime == "CUDA":
    cudaAtomicAdd(address, val)
  elif HippoRuntime == "HIP" or HippoRuntime == "HIP_CPU":
    hipAtomicAdd(address, val)
  else:
    simpleAtomicAdd(address, val)

template hippoAtomicSub*(address: ptr[int32]; val: int32): int32 =
  ## Atomically subtract and return the previous value.
  when HippoRuntime == "CUDA":
    cudaAtomicSub(address, val)
  elif HippoRuntime == "HIP" or HippoRuntime == "HIP_CPU":
    hipAtomicSub(address, val)
  else:
    simpleAtomicSub(address, val)

template hippoAtomicSub*(address: ptr[uint32]; val: uint32): uint32 =
  ## Atomically subtract and return the previous value.
  when HippoRuntime == "CUDA":
    cudaAtomicSub(address, val)
  elif HippoRuntime == "HIP" or HippoRuntime == "HIP_CPU":
    hipAtomicSub(address, val)
  else:
    simpleAtomicSub(address, val)

template hippoAtomicExch*(address: ptr[int32]; val: int32): int32 =
  ## Atomically exchange and return the previous value.
  when HippoRuntime == "CUDA":
    cudaAtomicExch(address, val)
  elif HippoRuntime == "HIP" or HippoRuntime == "HIP_CPU":
    hipAtomicExch(address, val)
  else:
    simpleAtomicExch(address, val)

template hippoAtomicExch*(address: ptr[uint32]; val: uint32): uint32 =
  ## Atomically exchange and return the previous value.
  when HippoRuntime == "CUDA":
    cudaAtomicExch(address, val)
  elif HippoRuntime == "HIP" or HippoRuntime == "HIP_CPU":
    hipAtomicExch(address, val)
  else:
    simpleAtomicExch(address, val)

template hippoAtomicCAS*(address: ptr[int32]; compare: int32; val: int32): int32 =
  ## Atomically compare-and-swap and return the previous value.
  when HippoRuntime == "CUDA":
    cudaAtomicCAS(address, compare, val)
  elif HippoRuntime == "HIP" or HippoRuntime == "HIP_CPU":
    hipAtomicCAS(address, compare, val)
  else:
    simpleAtomicCAS(address, compare, val)

template hippoAtomicCAS*(address: ptr[uint32]; compare: uint32; val: uint32): uint32 =
  ## Atomically compare-and-swap and return the previous value.
  when HippoRuntime == "CUDA":
    cudaAtomicCAS(address, compare, val)
  elif HippoRuntime == "HIP" or HippoRuntime == "HIP_CPU":
    hipAtomicCAS(address, compare, val)
  else:
    simpleAtomicCAS(address, compare, val)

when HippoRuntime == "HIP_CPU":
  proc hippoCpuAtomicExtremum[T: int32 | uint32](address: ptr T; value: T;
                                               minimum: static[bool]): T {.inline.} =
    ## Preserve old-value returns despite HIP-CPU's min/max fallback returning new values.
    result = hipAtomicCAS(address, T(0), T(0))
    while (if minimum: value < result else: value > result):
      let observed = hipAtomicCAS(address, result, value)
      if observed == result:
        return
      result = observed

template hippoAtomicMin*(address: ptr[int32]; val: int32): int32 =
  ## Atomically update with min and return the previous value.
  when HippoRuntime == "CUDA":
    cudaAtomicMin(address, val)
  elif HippoRuntime == "HIP_CPU":
    hippoCpuAtomicExtremum(address, val, true)
  elif HippoRuntime == "HIP":
    hipAtomicMin(address, val)
  else:
    simpleAtomicMin(address, val)

template hippoAtomicMin*(address: ptr[uint32]; val: uint32): uint32 =
  ## Atomically update with min and return the previous value.
  when HippoRuntime == "CUDA":
    cudaAtomicMin(address, val)
  elif HippoRuntime == "HIP_CPU":
    hippoCpuAtomicExtremum(address, val, true)
  elif HippoRuntime == "HIP":
    hipAtomicMin(address, val)
  else:
    simpleAtomicMin(address, val)

template hippoAtomicMax*(address: ptr[int32]; val: int32): int32 =
  ## Atomically update with max and return the previous value.
  when HippoRuntime == "CUDA":
    cudaAtomicMax(address, val)
  elif HippoRuntime == "HIP_CPU":
    hippoCpuAtomicExtremum(address, val, false)
  elif HippoRuntime == "HIP":
    hipAtomicMax(address, val)
  else:
    simpleAtomicMax(address, val)

template hippoAtomicMax*(address: ptr[uint32]; val: uint32): uint32 =
  ## Atomically update with max and return the previous value.
  when HippoRuntime == "CUDA":
    cudaAtomicMax(address, val)
  elif HippoRuntime == "HIP_CPU":
    hippoCpuAtomicExtremum(address, val, false)
  elif HippoRuntime == "HIP":
    hipAtomicMax(address, val)
  else:
    simpleAtomicMax(address, val)

template hippoAtomicAnd*(address: ptr[int32]; val: int32): int32 =
  ## Atomically AND and return the previous value.
  when HippoRuntime == "CUDA":
    cudaAtomicAnd(address, val)
  elif HippoRuntime == "HIP" or HippoRuntime == "HIP_CPU":
    hipAtomicAnd(address, val)
  else:
    simpleAtomicAnd(address, val)

template hippoAtomicAnd*(address: ptr[uint32]; val: uint32): uint32 =
  ## Atomically AND and return the previous value.
  when HippoRuntime == "CUDA":
    cudaAtomicAnd(address, val)
  elif HippoRuntime == "HIP" or HippoRuntime == "HIP_CPU":
    hipAtomicAnd(address, val)
  else:
    simpleAtomicAnd(address, val)

template hippoAtomicOr*(address: ptr[int32]; val: int32): int32 =
  ## Atomically OR and return the previous value.
  when HippoRuntime == "CUDA":
    cudaAtomicOr(address, val)
  elif HippoRuntime == "HIP" or HippoRuntime == "HIP_CPU":
    hipAtomicOr(address, val)
  else:
    simpleAtomicOr(address, val)

template hippoAtomicOr*(address: ptr[uint32]; val: uint32): uint32 =
  ## Atomically OR and return the previous value.
  when HippoRuntime == "CUDA":
    cudaAtomicOr(address, val)
  elif HippoRuntime == "HIP" or HippoRuntime == "HIP_CPU":
    hipAtomicOr(address, val)
  else:
    simpleAtomicOr(address, val)

template hippoAtomicXor*(address: ptr[int32]; val: int32): int32 =
  ## Atomically XOR and return the previous value.
  when HippoRuntime == "CUDA":
    cudaAtomicXor(address, val)
  elif HippoRuntime == "HIP" or HippoRuntime == "HIP_CPU":
    hipAtomicXor(address, val)
  else:
    simpleAtomicXor(address, val)

template hippoAtomicXor*(address: ptr[uint32]; val: uint32): uint32 =
  ## Atomically XOR and return the previous value.
  when HippoRuntime == "CUDA":
    cudaAtomicXor(address, val)
  elif HippoRuntime == "HIP" or HippoRuntime == "HIP_CPU":
    hipAtomicXor(address, val)
  else:
    simpleAtomicXor(address, val)

# Page-locked Host Memory
const
  HippoHostAllocDefault* = 0'u32
  HippoHostAllocPortable* = 1'u32
  HippoHostAllocMapped* = 2'u32
  HippoHostAllocWriteCombined* = 4'u32

template hippoHostAlloc*(size: int; flags: uint32 = HippoHostAllocDefault): pointer =
  ## Allocate host memory, optionally portable across devices or mapped for kernels.
  ## Free with hippoHostFree after all device users finish. HIP-CPU and SIMPLE use
  ## ordinary host memory; they do not emulate physical pinning or write combining.
  var hostPtr: pointer
  when HippoRuntime == "CUDA":
    handleError(cudaHostAlloc(addr hostPtr, size.csize_t, flags))
  elif HippoRuntime == "HIP" or HippoRuntime == "HIP_CPU":
    handleError(hipHostAlloc(addr hostPtr, size.csize_t, flags))
  else:
    # For SIMPLE, use regular alloc
    hostPtr = alloc(size)
  hostPtr

const
  HippoHostRegisterDefault* = 0'u32
  HippoHostRegisterPortable* = 1'u32
  HippoHostRegisterMapped* = 2'u32
  HippoHostRegisterReadOnly* = 8'u32

proc hippoHostRegister*(host: pointer; size: int;
                        flags: uint32 = HippoHostRegisterMapped) =
  ## Pin and optionally map an existing host memory range into device address space.
  ## No-op on SIMPLE where host memory is already directly addressable.
  when HippoRuntime == "CUDA":
    handleError(cudaHostRegister(host, size.csize_t, flags.cuint))
  elif HippoRuntime == "HIP" or HippoRuntime == "HIP_CPU":
    handleError(hipHostRegister(host, size.csize_t, flags.cuint))
  else:
    discard host; discard size; discard flags

proc hippoHostUnregister*(host: pointer) =
  ## Unregister a host memory range previously registered with hippoHostRegister.
  when HippoRuntime == "CUDA":
    handleError(cudaHostUnregister(host))
  elif HippoRuntime == "HIP" or HippoRuntime == "HIP_CPU":
    handleError(hipHostUnregister(host))
  else:
    discard host

proc hippoHostGetDevicePointer*(host: pointer): pointer =
  ## Borrow the current device's alias of mapped host memory, without copying it.
  ## The host allocation must outlive all kernel accesses; do not free this alias.
  when HippoRuntime == "CUDA":
    handleError(cudaHostGetDevicePointer(addr result, host, 0))
  elif HippoRuntime == "HIP" or HippoRuntime == "HIP_CPU":
    handleError(hipHostGetDevicePointer(addr result, host, 0))
  else:
    result = host

template hippoHostFree*(p: pointer) =
  ## Free page-locked host memory.
  when HippoRuntime == "CUDA":
    handleError(cudaFreeHost(p))
  elif HippoRuntime == "HIP" or HippoRuntime == "HIP_CPU":
    handleError(hipHostFree(p))
  else:
    dealloc(p)

# Events for Timing
when HippoRuntime == "CUDA":
  type HippoEvent* = cudaEvent_t
elif HippoRuntime == "HIP" or HippoRuntime == "HIP_CPU":
  type HippoEvent* = hipEvent_t
else:
  type HippoEvent* = pointer
  const
    HippoEventDefault* = 0'u32
    HippoEventBlockingSync* = 1'u32
    HippoEventDisableTiming* = 2'u32
    HippoEventInterprocess* = 4'u32
    HippoErrorNotReady* = 600

template hippoEventCreate*(): HippoEvent =
  ## Create a timing event.
  var event: HippoEvent
  when HippoRuntime == "CUDA":
    handleError(cudaEventCreate(addr event))
  elif HippoRuntime == "SIMPLE":
    event = nil
  else:
    handleError(hipEventCreate(addr event))
  event

template hippoEventDestroy*(event: HippoEvent) =
  ## Destroy a timing event.
  when HippoRuntime == "CUDA":
    handleError(cudaEventDestroy(event))
  elif HippoRuntime == "SIMPLE":
    discard
  else:
    handleError(hipEventDestroy(event))

template hippoEventCreateWithFlags*(flags: uint32 = 0'u32): HippoEvent =
  ## Create a timing event with explicit runtime flags.
  var event: HippoEvent
  when HippoRuntime == "CUDA":
    handleError(cudaEventCreateWithFlags(addr event, flags))
  elif HippoRuntime == "SIMPLE":
    event = nil
  else:
    handleError(hipEventCreateWithFlags(addr event, flags))
  event

template hippoEventRecord*(event: HippoEvent, stream: HippoStream = nil) =
  ## Record an event on a stream.
  when HippoRuntime == "CUDA":
    handleError(cudaEventRecord(event, stream))
  elif HippoRuntime == "SIMPLE":
    discard
  else:
    handleError(hipEventRecord(event, stream))

template hippoEventQuery*(event: HippoEvent): bool =
  ## Return true when the event has completed and false when it is still pending.
  ## On HIP-CPU, this behaves as a blocking synchronize because hipEventQuery is not declared.
  block:
    when HippoRuntime == "CUDA":
      let err = cudaEventQuery(event)
      if err == HippoErrorNotReady:
        false
      else:
        handleError(err)
        true
    elif HippoRuntime == "SIMPLE":
      true
    else:
      let err = hipEventQuery(event)
      if err == HippoErrorNotReady:
        false
      else:
        handleError(err)
        true

template hippoEventSynchronize*(event: HippoEvent) =
  ## Wait for an event to complete.
  when HippoRuntime == "CUDA":
    handleError(cudaEventSynchronize(event))
  elif HippoRuntime == "SIMPLE":
    discard
  else:
    handleError(hipEventSynchronize(event))

template hippoEventElapsedTime*(start: HippoEvent, stop: HippoEvent): float32 =
  ## Get elapsed time between two events.
  var ms: cfloat
  when HippoRuntime == "CUDA":
    handleError(cudaEventElapsedTime(addr ms, start, stop))
  elif HippoRuntime == "SIMPLE":
    ms = 0.0
  else:
    handleError(hipEventElapsedTime(addr ms, start, stop))
  ms.float32

# Device Properties
when HippoRuntime in ["HIP", "HIP_CPU", "CUDA"]:
  proc hippoGetDeviceCount*(): cint =
    ## Enumerate devices; HIP-CPU returns its single CPU device.
    when HippoRuntime == "CUDA":
      handleError(cudaGetDeviceCount(addr result))
    else:
      handleError(hipGetDeviceCount(addr result))

  proc hippoSetDevice*(device: cint) =
    ## Select a device on the calling host thread, before allocating its resources.
    ## Keep device-owned allocations and streams on that device until cleaned up.
    when HippoRuntime == "CUDA":
      handleError(cudaSetDevice(device))
    else:
      handleError(hipSetDevice(device))

when HippoRuntime == "CUDA":
  type HippoDeviceProp* = cudaDeviceProp
elif HippoRuntime == "HIP" or HippoRuntime == "HIP_CPU":
  type HippoDeviceProp* = hipDeviceProp_t
else:
  type HippoDeviceProp* = object
    deviceOverlap*: cint

template hippoGetDevice*(): cint =
  ## Get the current device index.
  var device: cint
  when HippoRuntime == "CUDA":
    handleError(cudaGetDevice(addr device))
  elif HippoRuntime == "SIMPLE":
    device = 0
  else:
    handleError(hipGetDevice(addr device))
  device

template hippoGetDeviceProperties*(prop: var HippoDeviceProp, device: cint) =
  ## Get device properties for the given device.
  when HippoRuntime == "CUDA":
    handleError(cudaGetDeviceProperties(addr prop, device))
  elif HippoRuntime == "SIMPLE":
    prop.deviceOverlap = 0
  else:
    handleError(hipGetDeviceProperties(addr prop, device))

proc hippoDeviceInfo*(): tuple[cuCount, ldsBytes, warpSize: int] =
  ## Query the current device for its compute unit count, shared memory bytes per
  ## block and warp size. The SIMPLE backend reports (1, 0, 1).
  when HippoRuntime == "SIMPLE":
    result = (1, 0, 1)
  else:
    var prop: HippoDeviceProp
    let device = hippoGetDevice()
    hippoGetDeviceProperties(prop, device)
    result = (int(prop.multiProcessorCount), int(prop.sharedMemPerBlock), int(prop.warpSize))

proc `=destroy`*(mem: var GpuMemory) =
  ## Automatically free device memory when the object goes out of scope
  if mem.p != nil:
    hippoFree(mem.p)
    mem.p = nil

proc hippoRefcopy[T](obj: ref T): GpuRef =
  ## Performs a shallow copy of a ref object to the GPU.
  let size = sizeof(T)
  result = hippoMalloc(size)
  hippoMemcpy(result, addr obj[], size, HippoMemcpyHostToDevice)

proc hippoRefcopy[T](gpuref: GpuRef): ref T =
  ## Copies gpu memory to a new ref object on the host
  let size = sizeof(T)
  result = new T
  hippoMemcpy(addr result[], gpuref, size, HippoMemcpyDeviceToHost)

proc hippoRefcopy[T](gpuref: GpuRef, target: ref T) =
  ## Copies gpu memory to a ref object on the host
  let size = sizeof(T)
  hippoMemcpy(addr target[], gpuref, size, HippoMemcpyDeviceToHost)

# -------------------
# Kernel Execution

when HippoRuntime == "HIP" or HippoRuntime == "HIP_CPU":
  macro hipLaunchKernelGGLWithTuple(
    kernel: untyped,
    gridDim: Dim3 = newDim3(1,1,1),
    blockDim: Dim3 = newDim3(1,1,1),
    sharedMemBytes: uint32 = 0,
    stream: HippoStream = nil,
    args: tuple
    ): untyped =

    var callNode = newCall(bindSym"hipLaunchKernelGGL")

    # add the fixed vars
    callNode.add kernel
    callNode.add gridDim
    callNode.add blockDim
    callNode.add sharedMemBytes
    callNode.add stream

    # add every value of the tuple
    for child in args:
      callNode.add child
    result = callNode

template hippoLaunchKernel*(
  kernel: untyped,                  ## The GPU kernel procedure to launch
  gridDim: Dim3 = newDim3(1,1,1),   ## default to a grid of 1 block
  blockDim: Dim3 = newDim3(1,1,1),  ## default to 1 thread per block
  sharedMemBytes: uint32 = 0,       ## dynamic shared memory amount to allocate
  stream: HippoStream = nil,        ## Which device stream to run under (defaults to null)
  args: untyped,     ## tuple of pointers to arguments (pointers to arguments! not arguments!) to pass to the GPU kernel
) =
  var result: HippoError
  ## Launch a kernel on the GPU.
  ## also checks if launchKernel() returns an error.
  ## Important: this only checks if the kernel launch was successful, not the kernel itself.
  ## If you need help debugging, you can call hippoSynchronize() to wait for the kernel to finish and report errors.

  when HippoRuntime == "HIP":
    var kernelArgs = args  # stack-allocated array of ptr pointer
    result = hipLaunchKernel(
      cast[pointer](kernel),
      gridDim,
      blockDim,
      cast[ptr pointer](addr kernelArgs[0]),
      sharedMemBytes,
      stream
    )
  elif HippoRuntime == "HIP_CPU":
    hipLaunchKernelGGLWithTuple(
      kernel,
      gridDim,
      blockDim,
      sharedMemBytes,
      stream,
      args
    )
    result = hipGetLastError()
  elif HippoRuntime == "CUDA":
    var kernelArgs = args  # stack-allocated array of ptr pointer
    result = cudaLaunchKernel(
      cast[pointer](kernel),
      gridDim,
      blockDim,
      cast[ptr pointer](addr kernelArgs[0]),
      sharedMemBytes,
      stream
    )
  elif HippoRuntime == "SIMPLE":
    simpleLaunchKernel(kernel, gridDim, blockDim, args, sharedMemBytes)
  else:
    raise newException(Exception, &"Unknown runtime: {HippoRuntime}")

  handleError(result)

# Cooperative Launch
template hippoLaunchCooperative*(
  kernel: untyped,
  gridDim: Dim3 = newDim3(1,1,1),
  blockDim: Dim3 = newDim3(1,1,1),
  sharedMemBytes: uint32 = 0,
  stream: HippoStream = nil,
  args: untyped,
) =
  ## Launch a kernel using cooperative launch API, enabling grid-wide sync.
  ## The kernel can call hippoGridSync() for grid-level barriers.
  when HippoRuntime == "CUDA":
    var kernelArgs = args
    handleError(cudaLaunchCooperativeKernel(cast[pointer](kernel), gridDim, blockDim,
      cast[ptr pointer](addr kernelArgs[0]), sharedMemBytes.csize_t, stream))
  elif HippoRuntime == "HIP":
    var kernelArgs = args
    handleError(hipLaunchCooperativeKernel(
      cast[pointer](kernel), gridDim, blockDim,
      cast[ptr pointer](addr kernelArgs[0]),
      sharedMemBytes.csize_t, stream))
  elif HippoRuntime == "SIMPLE":
    simpleLaunchKernel(kernel, gridDim, blockDim, args, sharedMemBytes)
  else:
    {.error: "hippoLaunchCooperative not yet implemented for " & HippoRuntime & "/" & HipPlatform.}

when HippoRuntime in ["HIP", "CUDA"]:
  proc hippoGridSyncImpl() {.importcpp: """
    do {
      cooperative_groups::grid_group __hippo_grid = cooperative_groups::this_grid();
      __hippo_grid.sync();
    } while(0)""", header: (if HippoRuntime == "CUDA": "cooperative_groups.h"
                           else: "hip/hip_cooperative_groups.h"), nodecl.}

template hippoGridSync*() =
  ## Grid-wide barrier. All blocks must reach this point before any proceed.
  ## Only valid inside a kernel launched with hippoLaunchCooperative.
  when HippoRuntime in ["HIP", "CUDA"]:
    hippoGridSyncImpl()
  elif HippoRuntime == "SIMPLE":
    hippoSyncthreads()
  else:
    {.error: "hippoGridSync not yet implemented for " & HippoRuntime.}

proc hippoMaxActiveBlocksPerSM*(kernel: pointer; blockSize: int;
                                sharedMem: int = 0): int =
  ## Query how many blocks of the given kernel can run concurrently per SM/CU.
  when HippoRuntime in ["HIP", "CUDA"]:
    var blocks: cint
    when HippoRuntime == "CUDA":
      handleError(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        addr blocks, kernel, cint(blockSize), csize_t(sharedMem)))
    else:
      handleError(hipOccupancyMaxActiveBlocksPerMultiprocessor(
        addr blocks, kernel, cint(blockSize), csize_t(sharedMem)))
    result = int(blocks)
  else:
    result = 1

# -------------------
# Macros
# these Nim macros wrap around the attributes required by cuda and hip (which are identical, and as such are here and not in hip.nim or cuda.nim).

when HippoRuntime in ["HIP", "CUDA"]:
  {.push warning[Deprecated]: off.}
  proc isSystemFloatAddAssign(node: NimNode): bool =
    ## Match only Nim's resolved floating-point compound addition.
    node.kind in {nnkInfix, nnkCall, nnkCommand} and node.len == 3 and
      node[0].kind == nnkSym and node[0].eqIdent("+=") and
      node[0].owner == bindSym"float64".owner and node[1].kind == nnkHiddenAddr and
      node[1][0].typeKind in {ntyFloat, ntyFloat32, ntyFloat64}
  {.pop.}

  proc rewriteDeviceFloatAddAssign(node: NimNode): NimNode =
    ## Replace the host-only helper and evaluate the destination only once.
    if isSystemFloatAddAssign(node):
      let
        target = rewriteDeviceFloatAddAssign(node[1][0])
        value = rewriteDeviceFloatAddAssign(node[2])
      return quote do:
        block:
          let destination = addr `target`
          destination[] = destination[] + `value`
    if node.len == 0:
      return node
    result = node.copyNimNode()
    for child in node:
      result.add(rewriteDeviceFloatAddAssign(child))

  macro gpuDeviceBody(body: typed): untyped =
    ## Lower compound addition after overload resolution.
    rewriteDeviceFloatAddAssign(body)

  proc prepareGpuDeviceBody(fn: NimNode) =
    ## Apply GPU-only translations to routines with a Nim body.
    if fn.body.kind != nnkEmpty:
      fn.body = newCall(bindSym"gpuDeviceBody", fn.body)

macro hippoGlobal*(fn: untyped): untyped =
  ## Declare a function as `__global__`. global functions are called from the host and run on the device.
  when HippoRuntime == "SIMPLE":
    # SIMPLE needs kernel bodies as iterators so we can yield at hippoSyncthreads.
    expectKind(fn, nnkProcDef)
    let name = fn[0]
    let generics = fn[1]
    let params = fn[3]
    let pragmas = if fn.len > 4 and fn[4].kind == nnkPragma: fn[4] else: newEmptyNode()
    let body = fn[^1]

    let iterBody = body.copyNimTree()

    let anonIter = newNimNode(nnkIteratorDef)
    anonIter.add(newEmptyNode())
    anonIter.add(newEmptyNode())
    anonIter.add(newEmptyNode())
    anonIter.add(newNimNode(nnkFormalParams).add(ident("bool")))
    anonIter.add(newTree(nnkPragma, ident("closure"), ident("gcsafe")))
    anonIter.add(newEmptyNode())
    anonIter.add(iterBody)

    let returnBody = newStmtList(newTree(nnkReturnStmt, anonIter))

    let newParams = params.copyNimTree()
    if newParams.len > 0:
      newParams[0] = bindSym"SimpleThread"
    else:
      newParams.insert(0, bindSym"SimpleThread")

    result = newNimNode(nnkProcDef)
    result.add(name)
    result.add(generics)
    result.add(newEmptyNode())
    result.add(newParams)
    result.add(pragmas)
    result.add(newEmptyNode())
    result.add(returnBody)
  else:
    let globalPragma: NimNode = quote:
      {. exportc, codegenDecl: "__global__ $# $#$#".}

    fn.addPragma(globalPragma[0])
    fn.addPragma(globalPragma[1])
    when HippoRuntime in ["HIP", "CUDA"]:
      prepareGpuDeviceBody(fn)
    result = quote do:
      {.push stackTrace: off, checks: off.}
      `fn`
      {.pop.}

macro hippoDevice*(fn: untyped): untyped =
  ## Declare fuctions for use on the `__device__` (the gpu),
  ## to be called by either `device` or `global` functions.
  when HippoRuntime != "SIMPLE":
    let globalPragma: NimNode = quote:
      {. exportc, codegenDecl: "__device__ $# $#$#".}

    fn.addPragma(globalPragma[0])
    fn.addPragma(globalPragma[1])
    when HippoRuntime in ["HIP", "CUDA"]:
      prepareGpuDeviceBody(fn)
  quote do:
    {.push stackTrace: off, checks: off.}
    `fn`
    {.pop.}


macro hippoDeviceInline*(fn: untyped): untyped =
  ## Declare a `__device__` function that is emitted into every translation unit
  ## that calls it. Device symbols do not link across translation units without
  ## relocatable device code, so library device helpers must be inline.
  when HippoRuntime != "SIMPLE":
    let globalPragma: NimNode = quote:
      {. inline, exportc, codegenDecl: "__device__ static inline $# $#$#".}

    fn.addPragma(globalPragma[0])
    fn.addPragma(globalPragma[1])
    fn.addPragma(globalPragma[2])
    when HippoRuntime in ["HIP", "CUDA"]:
      prepareGpuDeviceBody(fn)
  else:
    fn.addPragma(ident("inline"))
  quote do:
    {.push stackTrace: off, checks: off.}
    `fn`
    {.pop.}

macro hippoHost*(fn: untyped): untyped =
  ## Explicitly declare a function as a `__host__` function (cpu side).
  ## All functions default to `host` functions, so this is not required.
  when HippoRuntime != "SIMPLE":
    let globalPragma: NimNode = quote:
      {. exportc, codegenDecl: "__host__ $# $#$#".}

    fn.addPragma(globalPragma[0])
    fn.addPragma(globalPragma[1])
  quote do:
    {.push stackTrace: off, checks: off.}
    `fn`
    {.pop.}

macro hippoHostDevice*(fn: untyped): untyped =
  ## Declare a function as both `__host__` and `__device__`.
  ## This is useful for functions that are usable from either the host and the device.
  ## eg: `proc add(a: int, b: int) {.hippoHostDevice.} = a + b`
  when HippoRuntime != "SIMPLE":
    let globalPragma: NimNode = quote:
      {. exportc, codegenDecl: "__device__ __host__ $# $#$#".}

    fn.addPragma(globalPragma[0])
    fn.addPragma(globalPragma[1])
    when HippoRuntime in ["HIP", "CUDA"]:
      prepareGpuDeviceBody(fn)
  quote do:
    {.push stackTrace: off, checks: off.}
    `fn`
    {.pop.}

macro hippoHostDeviceInline*(fn: untyped): untyped =
  ## Declare a `__device__ __host__` function that is emitted into every
  ## translation unit that calls it, so it links from both host and device code.
  when HippoRuntime != "SIMPLE":
    let globalPragma: NimNode = quote:
      {. inline, exportc, codegenDecl: "__device__ __host__ static inline $# $#$#".}

    fn.addPragma(globalPragma[0])
    fn.addPragma(globalPragma[1])
    fn.addPragma(globalPragma[2])
    when HippoRuntime in ["HIP", "CUDA"]:
      prepareGpuDeviceBody(fn)
  else:
    fn.addPragma(ident("inline"))
  quote do:
    {.push stackTrace: off, checks: off.}
    `fn`
    {.pop.}

macro hippoShared*(v: untyped): untyped =
  ## Declared a variable as static shared memory `__shared__`.
  ## Shared memory is shared between threads in the same block.
  ## It is faster than global memory, but is limited in size. They are located on-chip.
  ## eg: `var cache {.hippoShared.}: array[256, float]`
  when HippoRuntime != "SIMPLE":
    quote do:
      {.push stackTrace: off, checks: off, noinit, exportc, codegenDecl: "__shared__ $# $#".}
      `v`
      {.pop.}
  else:
    result = newStmtList()
    for definition in v:
      if definition[^1].kind != nnkEmpty:
        error("Shared memory declarations cannot have initializers.", definition)
      for index in 0 ..< definition.len - 2:
        let
          alias = definition[index]
          storage = genSym(nskLet, "sharedView")
          site = newLit(v.lineInfo & ":" & alias.repr & ":" & storage.repr)
          memoryType = definition[^2]
        result.add quote do:
          let `storage` = simpleSharedMemory[`memoryType`](`site`)
          template `alias`: untyped = `storage`[]

macro hippoConstant*(v: untyped): untyped =
  ## Declared a variable as `__constant__`.
  ## Constants are read-only globals that are cached on-chip.
  ## constants are useful for data that is being read by all threads in a warp at the same time.
  ## if each thread in a warp accesses different addresses in constant memory,
  ## the accesses are serialized and this may cause a 16x slowdown.
  ## eg: `const N {.hippoConstant.} = 1024`
  when HippoRuntime != "SIMPLE":
    quote do:
      {.push stackTrace: off, checks: off, exportc, codegenDecl: "__constant__ $# $#".}
      `v`
      {.pop.}
  else:
    # TODO proper const vars
    quote do:
      `v`

macro hippoArgs*(args: varargs[untyped]): untyped =
  ## Automatically convert varargs for use with CUDA/HIP.
  ## CUDA/HIP expects an array of arguments or pointers depending on platform.
  when HippoRuntime == "HIP_CPU" or HippoRuntime == "SIMPLE":
    # Create a tuple constructor with original arguments
    var tupleNode = newNimNode(nnkTupleConstr)
    for arg in args:
      tupleNode.add(arg)
    result = tupleNode
  else:
    var seqNode = newNimNode(nnkBracket)
    for arg in args:
      seqNode.add(
        quote do:
          cast[ptr pointer](addr `arg`)
      )
    result = seqNode  # stack-allocated array literal (no heap alloc)

# -------------------
# Hippo Math Functions
# Runtime-agnostic math functions that work on device

template hippoExp*(x: cfloat): cfloat =
  ## Exponential function (e^x) for single-precision float
  when HippoRuntime == "CUDA":
    expf(x)
  elif HippoRuntime == "SIMPLE":
    # For SIMPLE backend, use Nim's math functions
    cfloat(math.exp(float(x)))
  else: # HIP, HIP_CPU
    expf(x)

template hippoExp*(x: cdouble): cdouble =
  ## Exponential function (e^x) for double-precision float
  when HippoRuntime == "CUDA":
    exp(x)
  elif HippoRuntime == "SIMPLE":
    # For SIMPLE backend, use Nim's math functions
    cdouble(math.exp(float(x)))
  else: # HIP, HIP_CPU
    exp(x)

template hippoLog*(x: cfloat): cfloat =
  ## Natural logarithm for single-precision float
  when HippoRuntime == "CUDA":
    logf(x)
  elif HippoRuntime == "SIMPLE":
    # For SIMPLE backend, use Nim's math functions
    cfloat(math.ln(float(x)))
  else: # HIP, HIP_CPU
    logf(x)

template hippoLog*(x: cdouble): cdouble =
  ## Natural logarithm for double-precision float
  when HippoRuntime == "CUDA":
    log(x)
  elif HippoRuntime == "SIMPLE":
    # For SIMPLE backend, use Nim's math functions
    cdouble(math.ln(float(x)))
  else: # HIP, HIP_CPU
    log(x)

template hippoSin*(x: cfloat): cfloat =
  ## Sine function for single-precision float
  when HippoRuntime == "CUDA":
    sinf(x)
  elif HippoRuntime == "SIMPLE":
    # For SIMPLE backend, use Nim's math functions
    cfloat(math.sin(float(x)))
  else: # HIP, HIP_CPU
    sinf(x)

template hippoCos*(x: cfloat): cfloat =
  ## Cosine function for single-precision float
  when HippoRuntime == "CUDA":
    cosf(x)
  elif HippoRuntime == "SIMPLE":
    # For SIMPLE backend, use Nim's math functions
    cfloat(math.cos(float(x)))
  else: # HIP, HIP_CPU
    cosf(x)

template hippoSqrt*(x: cfloat): cfloat =
  ## Square root function for single-precision float
  when HippoRuntime == "CUDA":
    sqrtf(x)
  elif HippoRuntime == "SIMPLE":
    # For SIMPLE backend, use Nim's math functions
    cfloat(math.sqrt(float(x)))
  else: # HIP, HIP_CPU
    sqrtf(x)

template hippoPow*(base: cfloat, exp: cfloat): cfloat =
  ## Power function (base^exp) for single-precision float
  when HippoRuntime == "CUDA":
    powf(base, exp)
  elif HippoRuntime == "SIMPLE":
    # For SIMPLE backend, use Nim's math functions
    cfloat(math.pow(float(base), float(exp)))
  else: # HIP, HIP_CPU
    powf(base, exp)

template hippoPow*(base: cdouble, exp: cdouble): cdouble =
  ## Power function (base^exp) for double-precision float
  when HippoRuntime == "CUDA":
    pow(base, exp)
  elif HippoRuntime == "SIMPLE":
    # For SIMPLE backend, use Nim's math functions
    cdouble(math.pow(float(base), float(exp)))
  else: # HIP, HIP_CPU
    pow(base, exp)

template hippoFabsf*(x: cfloat): cfloat =
  when HippoRuntime == "SIMPLE":
    cfloat(abs(float(x)))
  else:
    fabsf(x)

template hippoFmaxf*(a: cfloat, b: cfloat): cfloat =
  when HippoRuntime == "SIMPLE":
    cfloat(max(float(a), float(b)))
  else:
    fmaxf(a, b)

template hippoRoundf*(x: cfloat): cfloat =
  when HippoRuntime == "SIMPLE":
    cfloat(math.round(float(x)))
  else:
    roundf(x)

template hippoExpf*(x: cfloat): cfloat =
  ## Exponential function (e^x) for single-precision float.
  ## cfloat-only alias for `hippoExp` that avoids the f32/f64 overload ambiguity.
  when HippoRuntime == "SIMPLE":
    cfloat(math.exp(float(x)))
  else:
    expf(x)

template hippoTanhf*(x: cfloat): cfloat =
  ## Hyperbolic tangent for single-precision float.
  when HippoRuntime == "SIMPLE":
    cfloat(math.tanh(float(x)))
  else:
    tanhf(x)

template hippoCoshf*(x: cfloat): cfloat =
  ## Hyperbolic cosine for single-precision float.
  when HippoRuntime == "SIMPLE":
    cfloat(math.cosh(float(x)))
  else:
    coshf(x)

template hippoRsqrtf*(x: cfloat): cfloat =
  ## Reciprocal square root (1/sqrt(x)) for single-precision float.
  when HippoRuntime == "SIMPLE":
    cfloat(1.0 / math.sqrt(float(x)))
  else:
    rsqrtf(x)

template hippoFminf*(a: cfloat, b: cfloat): cfloat =
  ## Minimum of two single-precision floats.
  when HippoRuntime == "SIMPLE":
    cfloat(min(float(a), float(b)))
  else:
    fminf(a, b)

template hippoFmaf*(a: cfloat, b: cfloat, c: cfloat): cfloat =
  ## Fused multiply-add (a * b + c) for single-precision float.
  when HippoRuntime == "SIMPLE":
    cfloat(float(a) * float(b) + float(c))
  else:
    fmaf(a, b, c)

template hippoShflDown*(val: cfloat, delta: int): cfloat =
  ## Warp shuffle down for float32. Returns the value from the lane
  ## `delta` positions below the calling lane within the same warp.
  shflDown(val, delta.cint)

template hippoShflDown*(val: cint, delta: int): cint =
  ## Warp shuffle down for int32.
  shflDown(val, delta.cint)

template hippoShfl*(val: cfloat, srcLane: int): cfloat =
  ## Warp shuffle: read float32 from srcLane (broadcast).
  shfl(val, srcLane.cint)

template hippoShfl*(val: cint, srcLane: int): cint =
  ## Warp shuffle: read int32 from srcLane (broadcast).
  shfl(val, srcLane.cint)

template hippoShflDown*(val: cuint, delta: int): cuint =
  ## Warp shuffle down for uint32.
  shflDown(val, delta.cint)

template hippoShflDown*(val: cfloat, delta: int, width: int): cfloat =
  ## Warp shuffle down for float32 within a sub-warp of `width` lanes.
  shflDown(val, delta.cint, width.cint)

template hippoShflDown*(val: cint, delta: int, width: int): cint =
  ## Warp shuffle down for int32 within a sub-warp of `width` lanes.
  shflDown(val, delta.cint, width.cint)

template hippoShflDown*(val: cuint, delta: int, width: int): cuint =
  ## Warp shuffle down for uint32 within a sub-warp of `width` lanes.
  shflDown(val, delta.cint, width.cint)

template hippoShflXor*(val: cfloat, laneMask: int): cfloat =
  ## Warp shuffle xor for float32: read the lane whose id is `lane xor laneMask`.
  shflXor(val, laneMask.cint)

template hippoShflXor*(val: cint, laneMask: int): cint =
  ## Warp shuffle xor for int32: read the lane whose id is `lane xor laneMask`.
  shflXor(val, laneMask.cint)

const HippoWarpSize* = WarpSize
  ## Warp/wavefront size for the current backend.

template hippoDynamicShared*(T: typedesc): ptr UncheckedArray[T] =
  ## Access the kernel dynamic shared memory block as an `UncheckedArray[T]`.
  ## The size is the `sharedMemBytes` argument given to `hippoLaunchKernel`.
  ## The base is 16-byte aligned; SIMPLE views require unmanaged element types.
  when HippoRuntime == "SIMPLE":
    simpleDynamicSharedMemory[T]()
  else:
    cast[ptr UncheckedArray[T]](dynamicSharedPtr())

proc warpReduceSum*(v: cfloat): cfloat {.hippoDeviceInline, used.} =
  ## Sum `v` across every lane of the warp with a shuffle-down ladder.
  ## The total is valid in lane 0; other lanes hold partial sums.
  result = v
  when HippoWarpSize == 64:
    result = result + hippoShflDown(result, 32)
  when HippoWarpSize >= 32:
    result = result + hippoShflDown(result, 16)
    result = result + hippoShflDown(result, 8)
    result = result + hippoShflDown(result, 4)
    result = result + hippoShflDown(result, 2)
    result = result + hippoShflDown(result, 1)

proc warpReduceMax*(v: cfloat): cfloat {.hippoDeviceInline, used.} =
  ## Reduce `v` to its maximum across every lane of the warp.
  ## The maximum is valid in lane 0; other lanes hold partial maxima.
  result = v
  when HippoWarpSize == 64:
    result = hippoFmaxf(result, hippoShflDown(result, 32))
  when HippoWarpSize >= 32:
    result = hippoFmaxf(result, hippoShflDown(result, 16))
    result = hippoFmaxf(result, hippoShflDown(result, 8))
    result = hippoFmaxf(result, hippoShflDown(result, 4))
    result = hippoFmaxf(result, hippoShflDown(result, 2))
    result = hippoFmaxf(result, hippoShflDown(result, 1))

when HippoRuntime == "SIMPLE":
  proc blockReduceSum*(v: cfloat, shared: ptr cfloat): cfloat {.used.} =
    ## Block-wide sum is not supported on the SIMPLE backend, because it needs a
    ## block barrier inside a device proc. This stub returns `v` unchanged.
    discard shared
    result = v
else:
  proc blockReduceSum*(v: cfloat, shared: ptr cfloat): cfloat {.hippoDeviceInline, used.} =
    ## Sum `v` across every thread of the block.
    ## `shared` must point at a caller-provided `{.hippoShared.}` array of at least
    ## (blockDim.x div HippoWarpSize) floats.
    ## The total is valid in thread 0 only; other threads hold partial sums.
    let
      warpSums = cast[ptr UncheckedArray[cfloat]](shared)
      lane = int(threadIdx.x) mod HippoWarpSize
      warpId = int(threadIdx.x) div HippoWarpSize
      warpCount = (int(blockDim.x) + HippoWarpSize - 1) div HippoWarpSize
    var total = warpReduceSum(v)
    if lane == 0:
      warpSums[warpId] = total
    hippoSyncthreads()
    if warpId == 0:
      total = if lane < warpCount: warpSums[lane] else: 0.0'f32
      total = warpReduceSum(total)
    result = total

const
  Sq5BitNoise1 = 0xd2a80a3f'u32
  Sq5BitNoise2 = 0xa884f197'u32
  Sq5BitNoise3 = 0x6C736F4B'u32
  Sq5BitNoise4 = 0xB79F3ABB'u32
  Sq5BitNoise5 = 0x1b56c4f5'u32

proc hippoRandUint32*(pos: uint32, seed: uint32): uint32 {.hippoHostDeviceInline.} =
  ## Hash `pos` and `seed` into a pseudorandom uint32 with SquirrelNoise5.
  ## Callable from both host and device code, and stable across backends.
  var mangled = pos
  mangled = mangled * Sq5BitNoise1
  mangled = mangled + seed
  mangled = mangled xor (mangled shr 9)
  mangled = mangled + Sq5BitNoise2
  mangled = mangled xor (mangled shr 11)
  mangled = mangled * Sq5BitNoise3
  mangled = mangled xor (mangled shr 13)
  mangled = mangled + Sq5BitNoise4
  mangled = mangled xor (mangled shr 15)
  mangled = mangled * Sq5BitNoise5
  mangled = mangled xor (mangled shr 17)
  result = mangled

template hippoHalfToFloat*(h: uint16): cfloat =
  ## Convert IEEE 754 half-precision (uint16) to float32.
  ## Uses hardware intrinsic on HIP/CUDA, software fallback on SIMPLE.
  halfToFloat(h)

template hippoFloatToHalf*(f: cfloat): uint16 =
  ## Convert float32 to IEEE 754 half-precision (uint16).
  ## Uses hardware intrinsic on HIP/CUDA, software fallback on SIMPLE.
  floatToHalf(f)

template hippoLoadU32*(p: ptr uint8): uint32 =
  ## Safe uint32 load from a byte pointer using __builtin_memcpy.
  ## Avoids strict aliasing violations that break cast[ptr uint32] on HIP/CUDA.
  loadU32(p)

template hippoLoadU64*(p: ptr uint8): uint64 =
  ## Safe uint64 load from a byte pointer using __builtin_memcpy.
  loadU64(p)

template hippoLoadF32x4*(p: ptr cfloat; x0, x1, x2, x3: var cfloat) =
  ## Safe 128-bit vectorized load of 4 consecutive float32 values.
  loadF32x4(p, x0, x1, x2, x3)

template hippoVsubss4*(a, b: cint): cint =
  ## Packed int8×4 saturated subtract: result[i] = clamp(a[i] - b[i], -128, 127)
  when HippoRuntime == "CUDA":
    {.error: "vsubss4 not yet implemented for CUDA".}
  elif HippoRuntime == "SIMPLE":
    block:
      var result: cint
      let ap = cast[ptr UncheckedArray[int8]](unsafeAddr a)
      let bp = cast[ptr UncheckedArray[int8]](unsafeAddr b)
      let rp = cast[ptr UncheckedArray[int8]](addr result)
      for i in 0..3:
        let v = int(ap[i]) - int(bp[i])
        rp[i] = int8(max(-128, min(127, v)))
      result
  else:
    vsubss4(a, b)

template hippoSdot4*(a, b: cint, c: cint): cint =
  ## 4×int8 dot product: treats a and b as 4 packed signed int8, accumulates into c.
  when HippoRuntime == "CUDA":
    {.error: "dp4a not yet implemented for CUDA".}
  elif HippoRuntime == "SIMPLE" or (HippoRuntime == "HIP" and HipPlatform == "spirv"):
    block:
      let ap = cast[ptr UncheckedArray[int8]](unsafeAddr a)
      let bp = cast[ptr UncheckedArray[int8]](unsafeAddr b)
      c + cint(ap[0]) * cint(bp[0]) + cint(ap[1]) * cint(bp[1]) +
          cint(ap[2]) * cint(bp[2]) + cint(ap[3]) * cint(bp[3])
  else:
    amdgcnSdot4(a, b, c)

# WMMA (Wave Matrix Multiply-Accumulate) for RDNA3+ wave32 GPUs.
# These are only available on HIP with RDNA3+ targets (gfx11xx).
when HippoRuntime == "HIP" and HipPlatform == "amd":
  type
    HippoWmmaHalf16* = WmmaHalf16
    HippoWmmaFloat8* = WmmaFloat8

  template hippoWmmaF32_16x16x16_f16*(a, b: HippoWmmaHalf16, c: HippoWmmaFloat8): HippoWmmaFloat8 =
    wmmaF32_16x16x16_f16_w32(a, b, c)

  template hippoWmmaSetF16*(v: var HippoWmmaHalf16, idx: int, val: uint16) =
    wmmaSetF16(v, idx.cint, val.cushort)

  template hippoWmmaGetF32*(v: HippoWmmaFloat8, idx: int): cfloat =
    wmmaGetF32(v, idx.cint)

  template hippoWmmaSetF32*(v: var HippoWmmaFloat8, idx: int, val: cfloat) =
    wmmaSetF32(v, idx.cint, val)

  template hippoWmmaZeroF32*(): HippoWmmaFloat8 =
    wmmaZeroF32()

# OpenGL buffer interoperability used by Chapter 8.
when HippoRuntime == "CUDA" or (HippoRuntime == "HIP" and HipPlatform != "spirv"):
  const
    GLDeviceListCurrentFrame = 2'i32
    GraphicsRegisterWriteDiscard = 2'u32

  proc hippoUseGLDevice*(): cint =
    ## Select the compute device associated with the current OpenGL context.
    ## Call this after making GL current, before creating compute resources.
    let capacity = hippoGetDeviceCount()
    if capacity <= 0:
      raise newException(ValueError, "No compute device is available for OpenGL interop.")
    var
      devices = newSeq[cint](int(capacity))
      count: cuint
    when HippoRuntime == "CUDA":
      handleError(cudaGLGetDevices(addr count, addr devices[0], cuint(capacity), GLDeviceListCurrentFrame))
    else:
      handleError(hipGLGetDevices(addr count, addr devices[0], cuint(capacity), GLDeviceListCurrentFrame))
    if count == 0:
      raise newException(ValueError, "The OpenGL context has no associated compute device.")
    result = devices[0]
    hippoSetDevice(result)

  proc hippoGraphicsGLRegisterBuffer*(buffer: cuint;
                                     writeDiscard = true): HippoGraphicsResource =
    ## Register a GL buffer once, keeping its GL context current for interop calls.
    ## Write-discard requires overwriting the entire buffer on each mapping.
    let flags = if writeDiscard: GraphicsRegisterWriteDiscard else: 0'u32
    when HippoRuntime == "CUDA":
      handleError(cudaGraphicsGLRegisterBuffer(addr result, buffer, flags))
    else:
      handleError(hipGraphicsGLRegisterBuffer(addr result, buffer, flags))

  proc hippoGraphicsMap*(resource: HippoGraphicsResource; stream: HippoStream) =
    ## Map a registered GL buffer for compute; GL must not access it until unmapped.
    var handle = resource
    when HippoRuntime == "CUDA":
      handleError(cudaGraphicsMapResources(1, addr handle, stream))
    else:
      handleError(hipGraphicsMapResources(1, addr handle, stream))

  proc hippoGraphicsMappedPointer*(resource: HippoGraphicsResource): tuple[
      data: pointer, sizeBytes: int] =
    ## Borrow a mapped pointer; never free it or retain it across unmapping.
    var size: csize_t
    when HippoRuntime == "CUDA":
      handleError(cudaGraphicsResourceGetMappedPointer(addr result.data, addr size, resource))
    else:
      handleError(hipGraphicsResourceGetMappedPointer(addr result.data, addr size, resource))
    result.sizeBytes = int(size)

  proc hippoGraphicsUnmap*(resource: HippoGraphicsResource; stream: HippoStream) =
    ## Return ownership to GL after preceding kernels in the supplied stream.
    var handle = resource
    when HippoRuntime == "CUDA":
      handleError(cudaGraphicsUnmapResources(1, addr handle, stream))
    else:
      handleError(hipGraphicsUnmapResources(1, addr handle, stream))

  proc hippoGraphicsUnregister*(resource: HippoGraphicsResource) =
    ## Release the compute registration while GL is current, before deleting its buffer.
    when HippoRuntime == "CUDA":
      handleError(cudaGraphicsUnregisterResource(resource))
    else:
      handleError(hipGraphicsUnregisterResource(resource))

# Float32 texture views used by Chapter 7's heat simulation.
when HippoRuntime in ["HIP", "HIP_CPU", "CUDA"]:
  template hippoMallocPitch*(widthBytes, height: int): untyped =
    ## Allocate pitched rows and return (memory: GpuRef, pitchBytes: int).
    ## Width is in bytes; free the allocation through the returned GpuRef.
    block:
      let
        rowBytes = widthBytes
        rows = height
      if rowBytes <= 0 or rows <= 0:
        raise newException(ValueError, "Pitched allocation dimensions must be positive.")
      var
        memory = GpuRef()
        pitch: csize_t
      when HippoRuntime == "CUDA":
        handleError(cudaMallocPitch(addr memory.p, addr pitch, csize_t(rowBytes), csize_t(rows)))
      else:
        handleError(hipMallocPitch(addr memory.p, addr pitch, csize_t(rowBytes), csize_t(rows)))
      (memory: memory, pitchBytes: int(pitch))

  template hippoMemcpy2D*(dst: pointer; dstPitchBytes: int; src: pointer;
                         srcPitchBytes, widthBytes, height: int; kind: HippoMemcpyKind) =
    ## Copy logical rows between linear or pitched allocations; sizes are in bytes.
    when HippoRuntime == "CUDA":
      handleError(cudaMemcpy2D(dst, csize_t(dstPitchBytes), src, csize_t(srcPitchBytes),
                              csize_t(widthBytes), csize_t(height), kind))
    else:
      handleError(hipMemcpy2D(dst, csize_t(dstPitchBytes), src, csize_t(srcPitchBytes),
                              csize_t(widthBytes), csize_t(height), kind))

  proc hippoCreateFloatTexture1D*(memory: GpuRef; count: int): HippoFloatTexture =
    ## Borrow count float32 elements without copying; memory must outlive the texture.
    ## GPU backends use native texture objects; HIP-CPU reads the backing allocation.
    if count <= 0:
      raise newException(ValueError, "Texture element count must be positive.")
    when HippoRuntime == "HIP_CPU":
      result = HippoFloatTexture(data: cast[ptr UncheckedArray[cfloat]](memory.p),
        width: count, height: 1, pitchElements: count)
    elif HippoRuntime == "CUDA":
      handleError(cudaCreateFloatTexture1D(addr result, memory.p, csize_t(count)))
    else:
      handleError(hipCreateFloatTexture1D(addr result, memory.p, csize_t(count)))

  proc hippoCreateFloatTexture2D*(memory: GpuRef; width, height,
                                pitchBytes: int): HippoFloatTexture =
    ## Borrow pitched float32 rows with unnormalized coordinates, point sampling,
    ## and clamped edges. Memory must outlive the texture; its rows are not copied.
    ## HIP-CPU implements these sampling rules over ordinary host memory.
    if width <= 0 or height <= 0 or pitchBytes < width * sizeof(cfloat) or
        pitchBytes mod sizeof(cfloat) != 0:
      raise newException(ValueError, "Invalid float32 texture dimensions or row pitch.")
    when HippoRuntime == "HIP_CPU":
      result = HippoFloatTexture(data: cast[ptr UncheckedArray[cfloat]](memory.p),
        width: width, height: height, pitchElements: pitchBytes div sizeof(cfloat))
    elif HippoRuntime == "CUDA":
      handleError(cudaCreateFloatTexture2D(addr result, memory.p, csize_t(width),
        csize_t(height), csize_t(pitchBytes)))
    else:
      handleError(hipCreateFloatTexture2D(addr result, memory.p, csize_t(width),
        csize_t(height), csize_t(pitchBytes)))

  proc hippoDestroyFloatTexture*(texture: HippoFloatTexture) =
    ## Release a texture view before freeing its backing memory; HIP-CPU is a no-op.
    when HippoRuntime == "HIP_CPU":
      discard texture
    elif HippoRuntime == "CUDA":
      handleError(cudaDestroyTextureObject(texture))
    else:
      handleError(hipDestroyTextureObject(texture))

  proc hippoTex1DFetch*(texture: HippoFloatTexture; index: cint): cfloat {.hippoDeviceInline.} =
    ## Fetch a float32 element by integer index from a linear texture view.
    when HippoRuntime == "HIP_CPU":
      if index < 0 or int(index) >= texture.width:
        result = 0.0'f32
      else:
        result = texture.data[int(index)]
    elif HippoRuntime == "CUDA":
      result = cudaTex1DFetch(texture, index)
    else:
      result = hipTex1DFetch(texture, index)

  proc hippoTex2D*(texture: HippoFloatTexture; x, y: cfloat): cfloat {.hippoDeviceInline.} =
    ## Point-sample finite, unnormalized coordinates with clamped edges.
    ## Pixel (x, y) has its center at (x + 0.5, y + 0.5).
    when HippoRuntime == "HIP_CPU":
      let
        column = min(max(int(x), 0), texture.width - 1)
        row = min(max(int(y), 0), texture.height - 1)
      result = texture.data[row * texture.pitchElements + column]
    elif HippoRuntime == "CUDA":
      result = cudaTex2D(texture, x, y)
    else:
      result = hipTex2D(texture, x, y)
