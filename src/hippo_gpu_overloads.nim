## Device-safe replacements for Nim builtins that otherwise emit host calls.
## Match resolved system symbols so user-defined overloads keep their behavior.

import std/macros

{.push warning[Deprecated]: off.}
proc compoundAssignmentOperator(node: NimNode): NimNode =
  ## Return the arithmetic operator for a builtin that needs device lowering.
  if node.kind notin {nnkInfix, nnkCall, nnkCommand} or node.len != 3 or
      node[0].kind != nnkSym or node[0].owner != bindSym"float64".owner or
      node[1].kind != nnkHiddenAddr:
    return nil

  case node[1][0].typeKind
  of ntyFloat, ntyFloat32, ntyFloat64:
    case node[0].strVal
    of "+=": result = bindSym"+"
    of "-=": result = bindSym"-"
    of "*=": result = bindSym"*"
    of "/=": result = bindSym"/"
    else: discard
  of ntyInt..ntyInt64, ntyUInt..ntyUInt64:
    # Integer addition and subtraction already lower to compiler intrinsics.
    if node[0].eqIdent("*="):
      result = bindSym"*"
  else: discard
{.pop.}

proc lowerGpuBuiltins(node: NimNode): NimNode =
  ## Replace a host-only helper with arithmetic on the device.
  let operation = compoundAssignmentOperator(node)
  if operation != nil:
    let
      target = lowerGpuBuiltins(node[1][0])
      value = lowerGpuBuiltins(node[2])
    return quote do:
      block:
        let
          destination = addr `target`
          operand = `value`
        destination[] = `operation`(destination[], operand)
  if node.len == 0:
    return node
  result = node.copyNimNode()
  for child in node:
    result.add(lowerGpuBuiltins(child))

macro gpuDeviceBody(body: typed): untyped =
  ## Lower builtins after Nim resolves overloads.
  lowerGpuBuiltins(body)

proc prepareGpuDeviceBody*(fn: NimNode) =
  ## Route a routine with a Nim body through the GPU builtin replacements.
  if fn.body.kind != nnkEmpty:
    fn.body = newCall(bindSym"gpuDeviceBody", fn.body)
