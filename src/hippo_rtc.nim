## Translate a typed Nim kernel at build time and compile it with HIPRTC or
## NVRTC at run time. See tests/test_runtime_compilation.nim for a reduction.
##
## Import hippo_rtc alongside hippo. Pass a plain Nim proc to hippoRtcSource,
## listing any uint32 parameters to turn into compile-time device constants.
## Pass their values in that order to hippoCompileRtcKernel, launch with the
## remaining parameters as a tuple, and close the kernel when finished.
##
## The frontend supports numeric expressions, typed buffer indexing, local
## variables, if/while/range-for, thread coordinates, and block shared memory
## with hippoSyncthreads. Kernels use unchecked device arithmetic and indexing.
## Loading and launching require native AMD HIP or direct CUDA and the matching
## runtime compiler library. HIP-CPU and SIMPLE can inspect generated source.

import
  std/[macros, strutils],
  ./hippo

type
  HippoRtcError* = object of CatchableError
  HippoRtcSource*[Args: tuple] = object
    code: string
    specializationCount: int
  RtcEmitter = object
    locals: seq[NimNode]

const
  HippoRtcAvailable* = HippoRuntime == "CUDA" or
    (HippoRuntime == "HIP" and HipPlatform == "amd")
  RtcEntry = "hippo_rtc_kernel"

proc hippoRtcShared*[T](length: uint32): ptr UncheckedArray[T] =
  ## Declare a block-local shared array in a kernel passed to hippoRtcSource.
  ## Use this as a local initializer with a literal or specialization length.
  raise newException(HippoRtcError, "hippoRtcShared is only callable inside an RTC kernel")

proc sourceCode*[Args](source: HippoRtcSource[Args]): string =
  ## Return the device source for inspection or compiler diagnostics.
  source.code

proc rtcType(node: NimNode): string =
  ## Translate a supported scalar or buffer type to the device ABI.
  let typ = node.getTypeImpl
  if typ.kind == nnkPtrTy and typ[0].kind == nnkBracketExpr and
      typ[0][0].eqIdent("UncheckedArray") and typ[0][1].getTypeImpl.kind == nnkSym:
    return rtcType(typ[0][1]) & "*"
  if typ.kind == nnkSym:
    case typ.strVal
    of "bool": return "bool"
    of "float32": return "float"
    of "float", "float64": return "double"
    of "int32": return "int"
    of "uint32": return "unsigned int"
    of "int64": return "long long"
    of "uint64": return "unsigned long long"
    of "uint":
      when sizeof(uint) == 8: return "unsigned long long"
      else: return "unsigned int"
    of "int":
      when sizeof(int) == 8: return "long long"
      else: return "int"
    else: discard
  error("Unsupported RTC type: " & typ.repr, node)

proc rtcLocal(emitter: var RtcEmitter; node: NimNode): string =
  ## Give a Nim local or parameter a unique, C++-safe name.
  result = "arg" & $emitter.locals.len
  emitter.locals.add(node)

{.push warning[Deprecated]: off.}
proc symbolOwner(node: NimNode): NimNode =
  ## Identify a builtin by its defining module, including generic instances.
  node.owner
{.pop.}

proc rtcExpr(emitter: RtcEmitter; node: NimNode): string =
  ## Translate typed device expressions and reject unfamiliar AST nodes.
  case node.kind
  of nnkSym:
    let idx = emitter.locals.find(node)
    if idx >= 0:
      return "arg" & $idx
    if node == bindSym"true" or node == bindSym"false":
      return node.strVal
  of nnkDotExpr:
    if node[0].kind == nnkSym and node[1].kind == nnkSym and
        node[1].strVal in ["x", "y", "z"] and
        node[0] in [bindSym"threadIdx", bindSym"blockIdx", bindSym"blockDim", bindSym"gridDim"]:
      return node[0].strVal & "." & node[1].strVal
  of nnkIntLit..nnkInt64Lit:
    return "static_cast<" & rtcType(node) & ">(" & $node.intVal & ")"
  of nnkUIntLit..nnkUInt64Lit:
    return "static_cast<" & rtcType(node) & ">(" & $cast[uint64](node.intVal) & "ULL)"
  of nnkFloatLit..nnkFloat64Lit:
    let literal = $node.floatVal
    if literal.contains('.') or literal.contains('e'):
      return "static_cast<" & rtcType(node) & ">(" & literal & ")"
  of nnkHiddenDeref:
    return emitter.rtcExpr(node[0])
  of nnkStmtListExpr:
    if node.len == 2 and node[0].kind == nnkEmpty:
      return emitter.rtcExpr(node[1])
  of nnkHiddenStdConv, nnkHiddenSubConv, nnkConv:
    return "static_cast<" & rtcType(node) & ">(" & emitter.rtcExpr(node[1]) & ")"
  of nnkBracketExpr:
    if node.len == 2 and node[0].getTypeImpl.kind in {nnkPtrTy, nnkBracketExpr}:
      return emitter.rtcExpr(node[0]) & "[" & emitter.rtcExpr(node[1]) & "]"
  of nnkInfix, nnkPrefix:
    let operandType = node[1].getTypeImpl
    if node[0].kind == nnkSym and node[0].symbolOwner.eqIdent("system"):
      var op = node[0].strVal
      case op
      of "div": op = "/"
      of "mod": op = "%"
      of "shl": op = "<<"
      of "shr": op = ">>"
      of "and": op = if operandType.eqIdent("bool"): "&&" else: "&"
      of "or": op = if operandType.eqIdent("bool"): "||" else: "|"
      of "xor": op = "^"
      of "not": op = if operandType.eqIdent("bool"): "!" else: "~"
      of "+", "-", "*", "/", "==", "<", "<=", ">", ">=": discard
      else: error("Unsupported RTC operator: " & op, node)
      let left = emitter.rtcExpr(node[1])
      if node.kind == nnkPrefix:
        return "(" & op & left & ")"
      return "(" & left & " " & op & " " & emitter.rtcExpr(node[2]) & ")"
  else: discard
  error("Unsupported RTC expression: " & node.repr, node)

proc rtcStmt(emitter: var RtcEmitter; node: NimNode; indent: string): string =
  ## Translate the device statements supported by the RTC frontend.
  let inner = indent & "  "
  case node.kind
  of nnkStmtList:
    for child in node:
      result.add(emitter.rtcStmt(child, indent))
  of nnkLetSection, nnkVarSection:
    for decl in node:
      decl.expectKind(nnkIdentDefs)
      let value = decl[^1]
      for i in 0 ..< decl.len - 2:
        let
          name = emitter.rtcLocal(decl[i])
          typ = rtcType(decl[i])
        if value.kind == nnkCall and value[0].eqIdent("hippoRtcShared") and
            value[0].symbolOwner == bindSym"hippoRtcShared".symbolOwner:
          if indent != "  " or node.kind != nnkLetSection or decl.len != 3 or
              not typ.endsWith("*"):
            error("Declare an RTC shared array with a single top-level let binding", decl)
          let length = emitter.rtcExpr(value[1])
          result.add(indent & "static_assert(" & length &
            " > 0, \"RTC shared array length must be positive\");\n" &
            indent & "__shared__ " & typ[0 ..< ^1] & " " & name & "[" & length & "];\n")
        else:
          if node.kind == nnkLetSection:
            result.add(indent & typ & " const " & name)
          else:
            result.add(indent & typ & " " & name)
          if value.kind == nnkEmpty:
            result.add("{};\n")
          else:
            result.add(" = " & emitter.rtcExpr(value) & ";\n")
  of nnkAsgn:
    result = indent & emitter.rtcExpr(node[0]) & " = " &
      emitter.rtcExpr(node[1]) & ";\n"
  of nnkIfStmt:
    for branch in node:
      case branch.kind
      of nnkElifBranch:
        let keyword = if result.len == 0: "if" else: "else if"
        result.add(indent & keyword & " (" & emitter.rtcExpr(branch[0]) & ") {\n")
      of nnkElse:
        result.add(indent & "else {\n")
      else:
        error("Unsupported RTC branch", branch)
      result.add(emitter.rtcStmt(branch[^1], inner) & indent & "}\n")
  of nnkWhileStmt:
    result = indent & "while (" & emitter.rtcExpr(node[0]) & ") {\n" &
      emitter.rtcStmt(node[1], inner) & indent & "}\n"
  of nnkForStmt:
    if node.len != 3 or node[1].kind != nnkInfix or
        not node[1][0].eqIdent("..<") or not node[1][0].symbolOwner.eqIdent("system"):
      error("RTC for loops require a half-open integer range", node)
    let
      name = emitter.rtcLocal(node[0])
      typ = rtcType(node[0])
      first = emitter.rtcExpr(node[1][1])
      limit = emitter.rtcExpr(node[1][2])
    result = indent & "{\n" & inner & typ & " " & name & " = " & first & ";\n" &
      inner & typ & " const " & name & "End = " & limit & ";\n" &
      inner & "for (; " & name & " < " & name & "End; ++" & name & ") {\n" &
      emitter.rtcStmt(node[2], inner & "  ") & inner & "}\n" & indent & "}\n"
  of nnkCall:
    if node.len != 1 or node[0] != bindSym"hippoSyncthreads":
      error("Unsupported RTC call: " & node.repr, node)
    result = indent & "__syncthreads();\n"
  of nnkCommentStmt, nnkEmpty:
    discard
  of nnkDiscardStmt:
    if node[0].kind != nnkEmpty:
      result = indent & "(void)" & emitter.rtcExpr(node[0]) & ";\n"
  else:
    error("Unsupported RTC statement: " & node.repr, node)

macro hippoRtcSource*(kernel: typed; specialize: varargs[untyped]): untyped =
  ## Translate a plain Nim proc and capture the exact launch argument types.
  ## List uint32 parameters to specialize at runtime in the desired value order.
  if kernel.kind != nnkSym or kernel.symKind != nskProc:
    error("Expected a named RTC kernel proc", kernel)
  let
    impl = kernel.getImpl
    params = impl[3]
  if params[0].kind != nnkEmpty or impl[2].kind != nnkEmpty:
    error("RTC kernels must be non-generic and return no value", kernel)
  let argTypes = newNimNode(nnkTupleTy)
  var
    emitter: RtcEmitter
    abiParams: seq[string]
    specializationDecls = ""
    found = newSeq[bool](specialize.len)
  for decl in params[1 .. ^1]:
    if decl[^1].kind != nnkEmpty:
      error("RTC parameters cannot have defaults", decl)
    for i in 0 ..< decl.len - 2:
      let
        arg = decl[i]
        name = emitter.rtcLocal(arg)
        typ = rtcType(arg)
      var slot = -1
      for j, spec in specialize:
        if spec.eqIdent(arg):
          if slot >= 0:
            error("Duplicate RTC specialization parameter", spec)
          slot = j
      if slot >= 0:
        if typ != "unsigned int":
          error("RTC specialization parameters must be uint32", arg)
        found[slot] = true
        specializationDecls.add("  constexpr unsigned int " & name &
          " = HIPPO_RTC_SPEC_" & $slot & ";\n")
      else:
        if typ == "bool":
          error("RTC parameters require a numeric scalar or a typed buffer", arg)
        abiParams.add(typ & " " & name)
        argTypes.add(newIdentDefs(ident(name), decl[^2].copyNimTree))
  for i, matched in found:
    if not matched:
      error("Unknown RTC specialization parameter", specialize[i])
  let code = "extern \"C\" __global__ void " & RtcEntry & "(" &
    abiParams.join(", ") & ") {\n" & specializationDecls &
    emitter.rtcStmt(impl[^1], "  ") & "}\n"
  let sourceType = newTree(nnkBracketExpr, bindSym"HippoRtcSource", argTypes)
  result = newTree(nnkObjConstr, sourceType,
    newTree(nnkExprColonExpr, ident"code", newLit(code)),
    newTree(nnkExprColonExpr, ident"specializationCount", newLit(specialize.len)))

when HippoRtcAvailable:
  when HippoRuntime == "CUDA":
    const
      RtcHeader = "nvrtc.h"
      RtcPrefix = "nvrtc"
      DriverHeader = "cuda.h"
      DriverPrefix = "cu"
      DriverModule = "CUmodule"
      DriverFunction = "CUfunction"
      DriverLaunch = "cuLaunchKernel"
      ArtifactName = "PTX"
    {.passL: "-lnvrtc -lcuda".}

    type CudaContext {.importcpp: "CUcontext", header: DriverHeader.} = pointer

    proc currentContext(context: ptr CudaContext): cint {.
      importcpp: "cuCtxGetCurrent(@)", header: DriverHeader.}
      ## Get the CUDA context used by the current host thread.
    proc computeMajor(prop: HippoDeviceProp): cint {.
      importcpp: "#.major", header: "cuda_runtime.h".}
      ## Read the major CUDA compute capability.
    proc computeMinor(prop: HippoDeviceProp): cint {.
      importcpp: "#.minor", header: "cuda_runtime.h".}
      ## Read the minor CUDA compute capability.
  else:
    const
      RtcHeader = "hip/hiprtc.h"
      RtcPrefix = "hiprtc"
      DriverHeader = "hip/hip_runtime.h"
      DriverPrefix = "hip"
      DriverModule = "hipModule_t"
      DriverFunction = "hipFunction_t"
      DriverLaunch = "hipModuleLaunchKernel"
      ArtifactName = "Code"
    {.passL: "-lhiprtc".}

    proc gcnArchName(prop: HippoDeviceProp): cstring {.
      importcpp: "#.gcnArchName", header: DriverHeader.}
      ## Read the AMD GPU architecture and feature suffixes.

  type
    RtcProgram {.importcpp: RtcPrefix & "Program", header: RtcHeader.} = pointer
    RtcModule {.importcpp: DriverModule, header: DriverHeader.} = pointer
    RtcFunction {.importcpp: DriverFunction, header: DriverHeader.} = pointer
    HippoRtcKernel*[Args: tuple] = ref object
      module: RtcModule
      fn: RtcFunction
      device: cint
      when HippoRuntime == "CUDA":
        context: CudaContext

  {.push header: RtcHeader.}
  proc rtcCreate(program: ptr RtcProgram; source, name: cstring;
    headerCount: cint; headers, names: cstringArray): cint {.
    importcpp: RtcPrefix & "CreateProgram(@)".}
    ## Create a runtime compiler program from device source.
  proc rtcDestroy(program: ptr RtcProgram): cint {.
    importcpp: RtcPrefix & "DestroyProgram(@)".}
    ## Release a runtime compiler program.
  proc rtcCompile(program: RtcProgram; count: cint; opts: cstringArray): cint {.
    importcpp: RtcPrefix & "CompileProgram(@)".}
    ## Compile the program with the requested device options.
  proc rtcLogSize(program: RtcProgram; size: ptr csize_t): cint {.
    importcpp: RtcPrefix & "GetProgramLogSize(@)".}
    ## Get the compiler log size, including the terminator.
  proc rtcLog(program: RtcProgram; log: cstring): cint {.
    importcpp: RtcPrefix & "GetProgramLog(@)".}
    ## Copy the compiler log into caller-owned storage.
  proc rtcArtifactSize(program: RtcProgram; size: ptr csize_t): cint {.
    importcpp: RtcPrefix & "Get" & ArtifactName & "Size(@)".}
    ## Get the size of the compiled device image.
  proc rtcArtifact(program: RtcProgram; image: cstring): cint {.
    importcpp: RtcPrefix & "Get" & ArtifactName & "(@)".}
    ## Copy the compiled device image into caller-owned storage.
  {.pop.}

  {.push header: DriverHeader.}
  proc rtcLoad(module: ptr RtcModule; image: pointer): cint {.
    importcpp: DriverPrefix & "ModuleLoadData(@)".}
    ## Load the image into the current device context.
  proc rtcUnload(module: RtcModule): cint {.
    importcpp: DriverPrefix & "ModuleUnload(@)".}
    ## Unload the device module after pending work has completed.
  proc rtcGetFunction(fn: ptr RtcFunction; module: RtcModule; name: cstring): cint {.
    importcpp: DriverPrefix & "ModuleGetFunction(@)".}
    ## Resolve the generated entry point by name.
  proc rtcLaunch(fn: RtcFunction; gx, gy, gz, bx, by, bz, sharedBytes: cuint;
    stream: HippoStream; params, extra: ptr pointer): cint {.
    importcpp: DriverLaunch & "(@)".}
    ## Enqueue the runtime-compiled device function.
  {.pop.}

  proc rtcCheck(status: cint; action: string) =
    ## Report a compiler or driver failure with its operation and status.
    if status != 0:
      raise newException(HippoRtcError, action & " failed (" & $status & ")")

  proc compileImage[Args](source: HippoRtcSource[Args]; architecture: string;
      specializations: openArray[uint32]): string =
    ## Compile the generated source for one architecture and specialization.
    if source.code.len == 0 or specializations.len != source.specializationCount:
      raise newException(HippoRtcError, "RTC source requires " &
        $source.specializationCount & " specialization values")
    var options = @["--gpu-architecture=" & architecture]
    for i, value in specializations:
      options.add("-DHIPPO_RTC_SPEC_" & $i & "=" & $value & "u")

    var program: RtcProgram
    rtcCheck(rtcCreate(addr program, source.code.cstring, "hippo_kernel.cu",
      0, nil, nil), "Creating RTC program")
    defer: discard rtcDestroy(addr program)
    let cOptions = allocCStringArray(options)
    defer: deallocCStringArray(cOptions)
    let status = rtcCompile(program, options.len.cint, cOptions)
    if status != 0:
      var size: csize_t
      if rtcLogSize(program, addr size) == 0 and size > 1:
        var log = newString(size.int)
        if rtcLog(program, cast[cstring](addr log[0])) == 0:
          log.setLen(size.int - 1)
          raise newException(HippoRtcError, "RTC compilation failed (" & $status & "):\n" & log)
      rtcCheck(status, "RTC compilation")

    var size: csize_t
    rtcCheck(rtcArtifactSize(program, addr size), "Reading RTC image size")
    if size == 0:
      raise newException(HippoRtcError, "RTC compiler returned an empty image")
    result = newString(size.int)
    rtcCheck(rtcArtifact(program, cast[cstring](addr result[0])), "Reading RTC image")

  proc hippoCompileRtcKernel*[Args](source: HippoRtcSource[Args];
      specializations: openArray[uint32] = []): HippoRtcKernel[Args] =
    ## Compile and load a kernel for the current device. Release it with close.
    let device = hippoGetDevice()
    var prop: HippoDeviceProp
    hippoGetDeviceProperties(prop, device)
    when HippoRuntime == "CUDA":
      handleError(cudaFree(nil))
      var context: CudaContext
      rtcCheck(currentContext(addr context), "Getting CUDA context")
      let architecture = "compute_" & $computeMajor(prop) & $computeMinor(prop)
    else:
      let architecture = $gcnArchName(prop)
    let image = compileImage(source, architecture, specializations)

    result = HippoRtcKernel[Args](device: device)
    when HippoRuntime == "CUDA":
      result.context = context
    rtcCheck(rtcLoad(addr result.module, cast[pointer](image.cstring)), "Loading RTC module")
    let status = rtcGetFunction(addr result.fn, result.module, RtcEntry.cstring)
    if status != 0:
      discard rtcUnload(result.module)
      rtcCheck(status, "Finding RTC kernel")

  proc checkContext[Args](kernel: HippoRtcKernel[Args]) =
    ## Require the device and context used to load the module.
    if hippoGetDevice() != kernel.device:
      raise newException(HippoRtcError, "Select the device that compiled the RTC kernel")
    when HippoRuntime == "CUDA":
      var context: CudaContext
      rtcCheck(currentContext(addr context), "Getting CUDA context")
      if context != kernel.context:
        raise newException(HippoRtcError, "Select the CUDA context that compiled the RTC kernel")

  proc close*[Args](kernel: HippoRtcKernel[Args]) =
    ## Wait for device work and unload the kernel. Calls on a handle require
    ## external synchronization. Close on the same device and context as launch.
    if kernel != nil and kernel.module != nil:
      checkContext(kernel)
      hippoSynchronize()
      rtcCheck(rtcUnload(kernel.module), "Unloading RTC module")
      kernel.module = nil
      kernel.fn = nil

  proc hippoLaunchRtcKernel*[Args](kernel: HippoRtcKernel[Args]; args: Args;
      gridDim, blockDim: Dim3; stream: HippoStream = nil; sharedMemBytes: uint32 = 0) =
    ## Launch with the exact tuple type inferred from the Nim kernel signature.
    if kernel == nil or kernel.module == nil:
      raise newException(HippoRtcError, "RTC kernel is closed")
    checkContext(kernel)
    const count = block:
      var
        dummy: Args
        count = 0
      for _ in fields(dummy):
        inc count
      count
    var
      values = args
      addresses: array[count, pointer]
      i = 0
    for value in fields(values):
      addresses[i] = addr value
      inc i
    let params = when count == 0: nil else: addr addresses[0]
    rtcCheck(rtcLaunch(kernel.fn, gridDim.x, gridDim.y, gridDim.z,
      blockDim.x, blockDim.y, blockDim.z, sharedMemBytes, stream, params, nil),
      "Launching RTC kernel")
