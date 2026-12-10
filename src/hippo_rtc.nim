## Translate a typed Nim kernel at build time and compile it with HIPRTC or
## NVRTC at run time. See tests/test_runtime_compilation.nim for a reduction.
##
## Import hippo_rtc alongside hippo. Pass a plain Nim proc to hippoRtcSource,
## listing any uint32 parameters to turn into compile-time device constants.
## Pass their values in that order to hippoCompileRtcKernel, launch with the
## remaining parameters as a tuple, and close the kernel when finished.
##
## Kernels can call compatible Nim procs and funcs, including imported ones.
## Helpers use numeric scalars and plain object values containing scalar
## fields or zero-based fixed arrays of scalars. The kernel launch ABI uses
## numeric scalars and pointers to unchecked arrays of scalars.
##
## The frontend supports numeric expressions, typed buffer indexing, local
## variables, if/while/range-for, thread coordinates, and block shared memory
## with hippoSyncthreads. Kernels use unchecked device arithmetic and indexing.
## Loading and launching require native AMD HIP or direct CUDA and the matching
## runtime compiler library. HIP-CPU and SIMPLE can inspect generated source.

import
  std/[macros, math, strutils, typetraits],
  ./hippo

type
  HippoRtcError* = object of CatchableError
  HippoRtcSource*[Args: tuple] = object
    code: string
    specializationCount: int
  RtcProgramEmitter = ref object
    stack, records, helpers: seq[NimNode]
    recordCode, helperCode: string
  RtcEmitter = object
    program: RtcProgramEmitter
    locals: seq[NimNode]
    resultName: string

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

{.push warning[Deprecated]: off.}
proc symbolOwner(node: NimNode): NimNode =
  ## Identify a builtin by its defining module, including generic instances.
  node.owner
{.pop.}

proc fail(emitter: RtcEmitter; message: string; node: NimNode) =
  ## Report the unsupported source and the calls that reached it.
  var chain: seq[string]
  for fn in emitter.program.stack:
    chain.add(fn.symbolOwner.strVal & "." & fn.strVal)
  error(message & " (RTC call chain: " & chain.join(" -> ") & ")", node)

proc scalarType(typ: NimNode): string =
  ## Give a supported scalar type its C++ spelling.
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

proc abiType(typ: NimNode): string =
  ## Translate a scalar or a pointer to an unchecked scalar array.
  result = scalarType(typ)
  if typ.kind == nnkPtrTy and typ[0].kind == nnkBracketExpr and
      typ[0][0].eqIdent("UncheckedArray"):
    let item = scalarType(typ[0][1].getTypeImpl)
    if item.len != 0:
      result = item & "*"

proc recordFields(emitter: RtcEmitter; typ: NimNode): seq[NimNode] =
  ## Return the fields of a plain object in declaration order.
  if typ.kind != nnkObjectTy or typ[1].kind != nnkEmpty or typ[2].kind != nnkRecList:
    emitter.fail("Expected a plain RTC object", typ)
  for decl in typ[2]:
    if decl.kind != nnkIdentDefs:
      emitter.fail("RTC object inheritance and variants are unsupported", decl)
    for i in 0 ..< decl.len - 2:
      result.add(decl[i])

proc fieldDeclaration(emitter: RtcEmitter; field: NimNode; index: int): string =
  ## Emit a scalar field or a zero-based fixed array of scalars.
  let
    typ = field.getTypeImpl
    name = "field" & $index
    scalar = scalarType(typ)
  if scalar.len != 0:
    return scalar & " " & name
  if typ.kind == nnkBracketExpr and typ[0].eqIdent("array"):
    let
      bounds = typ[1]
      item = scalarType(typ[2].getTypeImpl)
    if item.len != 0 and bounds.kind == nnkInfix and bounds[0].eqIdent("..") and
        bounds[1].kind in nnkIntLit..nnkUInt64Lit and bounds[2].kind in nnkIntLit..nnkUInt64Lit and
        bounds[1].intVal == 0 and bounds[2].intVal >= 0:
      return item & " " & name & "[" & $(bounds[2].intVal + 1) & "]"
  emitter.fail("Unsupported RTC object field type: " & typ.repr, field)

proc rtcType(emitter: RtcEmitter; node: NimNode): string =
  ## Translate a device-local value type and emit its definition once.
  let typ = node.getTypeImpl
  result = abiType(typ)
  if result.len != 0:
    return
  if typ.kind != nnkObjectTy:
    emitter.fail("Unsupported RTC type: " & typ.repr, node)
  for i, record in emitter.program.records:
    if sameType(node, record):
      return "hippo_rtc_record_" & $i

  result = "hippo_rtc_record_" & $emitter.program.records.len
  emitter.program.records.add(node)
  emitter.program.recordCode.add("struct " & result & " {\n")
  for i, field in emitter.recordFields(typ):
    emitter.program.recordCode.add("  " & emitter.fieldDeclaration(field, i) & ";\n")
  emitter.program.recordCode.add("};\n")

proc fieldIndex(emitter: RtcEmitter; typ, field: NimNode): int =
  ## Resolve a typed field to its generated member.
  for i, member in emitter.recordFields(typ):
    if member.eqIdent(field):
      return i
  emitter.fail("Unknown RTC object field: " & field.repr, field)

proc rtcLocal(emitter: var RtcEmitter; node: NimNode): string =
  ## Give a Nim local or parameter a unique, C++-safe name.
  result = "arg" & $emitter.locals.len
  emitter.locals.add(node)

proc rtcExpr(emitter: var RtcEmitter; node: NimNode): string
proc rtcStmt(emitter: var RtcEmitter; node: NimNode; indent: string): string

proc rtcHelper(emitter: RtcEmitter; fn: NimNode): string =
  ## Visit a resolved helper and emit its definition after its dependencies.
  let program = emitter.program
  if fn in program.stack:
    emitter.fail("Recursive RTC helper: " & fn.repr, fn)
  let existing = program.helpers.find(fn)
  if existing >= 0:
    return "hippo_rtc_helper_" & $existing

  result = "hippo_rtc_helper_" & $program.helpers.len
  program.helpers.add(fn)
  program.stack.add(fn)
  defer: program.stack.setLen(program.stack.len - 1)
  let impl = fn.getImpl
  var helper = RtcEmitter(program: program)
  if impl.kind notin {nnkProcDef, nnkFuncDef} or impl.body.kind == nnkEmpty:
    helper.fail("RTC helper has no translatable Nim body: " & fn.repr, fn)

  # The declaration can still contain generic parameters. The resolved
  # signature has the concrete types and parameter symbols used by the body.
  var params: seq[string]
  for decl in fn.getTypeInst[0][1 .. ^1]:
    for i in 0 ..< decl.len - 2:
      let typ = helper.rtcType(decl[i])
      if typ.endsWith("*"):
        helper.fail("RTC helper parameters must be passed by value", decl[i])
      params.add(typ & " " & helper.rtcLocal(decl[i]))
  var
    returnType = "void"
    prologue = ""
    epilogue = ""
  if impl[3][0].kind != nnkEmpty:
    let value = impl[7]
    returnType = helper.rtcType(value)
    if returnType.endsWith("*"):
      helper.fail("RTC helper returns must be passed by value", value)
    helper.resultName = helper.rtcLocal(value)
    prologue = "  " & returnType & " " & helper.resultName & "{};\n"
    epilogue = "  return " & helper.resultName & ";\n"
  let body = helper.rtcStmt(impl.body, "  ")
  program.helperCode.add("__device__ static inline " & returnType & " " & result &
    "(" & params.join(", ") & ") {\n" & prologue & body & epilogue & "}\n")

proc rtcCall(emitter: var RtcEmitter; node: NimNode): string =
  ## Lower device builtins and descend into the resolved Nim callees.
  let fn = node[0]
  if fn.kind != nnkSym or fn.symKind notin {nskProc, nskFunc}:
    emitter.fail("RTC requires a direct call: " & node.repr, node)
  if fn.symbolOwner.eqIdent("system") and node.len in 2..3:
    let isBool = node[1].getTypeImpl.eqIdent("bool")
    var op = fn.strVal
    case op
    of "div": op = "/"
    of "mod": op = "%"
    of "shl": op = "<<"
    of "shr": op = ">>"
    of "and": op = if isBool: "&&" else: "&"
    of "or": op = if isBool: "||" else: "|"
    of "xor": op = "^"
    of "not": op = if isBool: "!" else: "~"
    of "+", "-", "*", "/", "==", "<", "<=", ">", ">=": discard
    else: op = ""
    if op.len != 0:
      let left = emitter.rtcExpr(node[1])
      if node.len == 2:
        return "(" & op & left & ")"
      return "(" & left & " " & op & " " & emitter.rtcExpr(node[2]) & ")"

  var callee: string
  if fn == bindSym"hippoSyncthreads":
    callee = "__syncthreads"
  elif fn in bindSym("sqrt", brClosed)[0 .. ^1]:
    case scalarType(node.getTypeImpl)
    of "float": callee = "sqrtf"
    of "double": callee = "sqrt"
    else: emitter.fail("RTC sqrt needs a floating-point scalar", node)
  else:
    callee = emitter.rtcHelper(fn)
  var args: seq[string]
  for i in 1 ..< node.len:
    args.add(emitter.rtcExpr(node[i]))
  callee & "(" & args.join(", ") & ")"

proc rtcObject(emitter: var RtcEmitter; node: NimNode): string =
  ## Lower a Nim constructor with its resolved type and defaulted fields.
  let
    typ = emitter.rtcType(node)
    obj = node.getTypeImpl
  var values = newSeq[string](emitter.recordFields(obj).len)
  for value in values.mitems:
    value = "{}"
  var previous = -1
  for i in 1 ..< node.len:
    let init = node[i]
    let index = emitter.fieldIndex(obj, init[0])
    if index <= previous:
      emitter.fail("RTC object initializers must follow declaration order", init)
    previous = index
    if init[1].kind == nnkBracket:
      var items: seq[string]
      for item in init[1]:
        items.add(emitter.rtcExpr(item))
      values[index] = "{" & items.join(", ") & "}"
    else:
      values[index] = emitter.rtcExpr(init[1])
  typ & "{" & values.join(", ") & "}"

proc rtcExpr(emitter: var RtcEmitter; node: NimNode): string =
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
    let typ = node[0].getTypeImpl
    if typ.kind == nnkObjectTy:
      return "(" & emitter.rtcExpr(node[0]) & ").field" & $emitter.fieldIndex(typ, node[1])
  of nnkIntLit..nnkInt64Lit:
    return "static_cast<" & emitter.rtcType(node) & ">(" & $node.intVal & ")"
  of nnkUIntLit..nnkUInt64Lit:
    return "static_cast<" & emitter.rtcType(node) & ">(" & $cast[uint64](node.intVal) & "ULL)"
  of nnkFloatLit..nnkFloat64Lit:
    let literal = $node.floatVal
    if literal.contains('.') or literal.contains('e'):
      return "static_cast<" & emitter.rtcType(node) & ">(" & literal & ")"
  of nnkHiddenDeref:
    if node[0].getTypeImpl.kind == nnkPtrTy:
      return emitter.rtcExpr(node[0])
  of nnkStmtListExpr:
    for i in 0 ..< node.len - 1:
      if node[i].kind notin {nnkCommentStmt, nnkEmpty}:
        emitter.fail("RTC expressions cannot contain nested statements", node[i])
    return emitter.rtcExpr(node[^1])
  of nnkHiddenStdConv, nnkHiddenSubConv, nnkConv:
    return "static_cast<" & emitter.rtcType(node) & ">(" & emitter.rtcExpr(node[1]) & ")"
  of nnkBracketExpr:
    if node.len == 2 and node[0].getTypeImpl.kind in {nnkPtrTy, nnkBracketExpr}:
      var index = node[1]
      if index.kind == nnkHiddenStdConv and index.getTypeImpl.kind == nnkBracketExpr and
          index.getTypeImpl[0].eqIdent("range"):
        index = index[1]
      return emitter.rtcExpr(node[0]) & "[" & emitter.rtcExpr(index) & "]"
  of nnkObjConstr:
    return emitter.rtcObject(node)
  of nnkCall, nnkCommand, nnkInfix, nnkPrefix:
    return emitter.rtcCall(node)
  else: discard
  emitter.fail("Unsupported RTC expression: " & node.repr, node)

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
          typ = emitter.rtcType(decl[i])
        if value.kind == nnkCall and value[0].eqIdent("hippoRtcShared") and
            value[0].symbolOwner == bindSym"hippoRtcShared".symbolOwner:
          if indent != "  " or emitter.program.stack.len != 1 or
              node.kind != nnkLetSection or decl.len != 3 or not typ.endsWith("*"):
            emitter.fail("Declare an RTC shared array with a single top-level kernel let binding", decl)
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
  of nnkAsgn, nnkFastAsgn:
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
        emitter.fail("Unsupported RTC branch", branch)
      result.add(emitter.rtcStmt(branch[^1], inner) & indent & "}\n")
  of nnkWhileStmt:
    result = indent & "while (" & emitter.rtcExpr(node[0]) & ") {\n" &
      emitter.rtcStmt(node[1], inner) & indent & "}\n"
  of nnkForStmt:
    if node.len != 3 or node[1].kind != nnkInfix or
        not node[1][0].eqIdent("..<") or not node[1][0].symbolOwner.eqIdent("system"):
      emitter.fail("RTC for loops require a half-open integer range", node)
    let
      name = emitter.rtcLocal(node[0])
      typ = emitter.rtcType(node[0])
      first = emitter.rtcExpr(node[1][1])
      limit = emitter.rtcExpr(node[1][2])
    result = indent & "{\n" & inner & typ & " " & name & " = " & first & ";\n" &
      inner & typ & " const " & name & "End = " & limit & ";\n" &
      inner & "for (; " & name & " < " & name & "End; ++" & name & ") {\n" &
      emitter.rtcStmt(node[2], inner & "  ") & inner & "}\n" & indent & "}\n"
  of nnkReturnStmt:
    var value = emitter.resultName
    case node[0].kind
    of nnkAsgn, nnkFastAsgn:
      result.add(emitter.rtcStmt(node[0], indent))
    of nnkEmpty: discard
    else: value = emitter.rtcExpr(node[0])
    result.add(indent & "return" & (if value.len == 0: "" else: " " & value) & ";\n")
  of nnkCall, nnkCommand, nnkInfix, nnkPrefix:
    result = indent & emitter.rtcCall(node) & ";\n"
  of nnkCommentStmt, nnkEmpty:
    discard
  of nnkDiscardStmt:
    if node[0].kind != nnkEmpty:
      result = indent & "(void)" & emitter.rtcExpr(node[0]) & ";\n"
  else:
    emitter.fail("Unsupported RTC statement: " & node.repr, node)

macro hippoRtcSource*(kernel: typed; specialize: varargs[untyped]): untyped =
  ## Translate a plain Nim proc and capture the exact launch argument types.
  ## List uint32 parameters to specialize at runtime in the desired value order.
  if kernel.kind != nnkSym or kernel.symKind != nskProc:
    error("Expected a named RTC kernel proc", kernel)
  let
    impl = kernel.getImpl
    params = impl[3]
    program = RtcProgramEmitter(stack: @[kernel])
    argTypes = newNimNode(nnkTupleTy)
  if params[0].kind != nnkEmpty or impl[2].kind != nnkEmpty:
    error("RTC kernels must be non-generic and return no value", kernel)
  var
    emitter = RtcEmitter(program: program)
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
        typ = abiType(arg.getTypeImpl)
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
        if typ.len == 0 or typ == "bool":
          error("RTC parameters require a numeric scalar or a typed buffer", arg)
        abiParams.add(typ & " " & name)
        argTypes.add(newIdentDefs(ident(name), decl[^2].copyNimTree))
  for i, matched in found:
    if not matched:
      error("Unknown RTC specialization parameter", specialize[i])

  let
    body = emitter.rtcStmt(impl.body, "  ")
    code = program.recordCode & program.helperCode &
      "extern \"C\" __global__ void " & RtcEntry & "(" &
      abiParams.join(", ") & ") {\n" & specializationDecls & body & "}\n"
    sourceType = newTree(nnkBracketExpr, bindSym"HippoRtcSource", argTypes)
  result = newStmtList()
  for record in program.records:
    let
      typ = record.getTypeInst
      message = newLit("RTC objects must be trivially copyable: " & typ.repr)
    result.add quote do:
      static:
        doAssert supportsCopyMem(typedesc[`typ`]), `message`
  result.add newTree(nnkObjConstr, sourceType,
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
