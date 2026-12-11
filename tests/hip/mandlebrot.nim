## Manual Mandelbrot and Julia set demo.
## Click or drag in the left panel to render its Julia set on the right.
## The Mandelbrot image is saved to mandlebrot.png at startup.

import
  boxy, pixie, opengl, windy,
  hippo

const
  Dim = 1000
  BlockSize = 256'u32
  ViewScale = 1.5'f32

proc planeCoordinate(pixel: int): cfloat {.hippoHostDeviceInline.} =
  ## Map an image coordinate to the same complex-plane axis on host and device.
  ViewScale * (1'f32 - 2'f32 * cfloat(pixel) / cfloat(Dim))

proc inSet(zReal, zImag, cReal, cImag: cfloat): uint8 {.hippoDeviceInline.} =
  ## Evaluate whether z stays bounded under repeated z² + c.
  var
    real = zReal
    imag = zImag
  for _ in 0 ..< 200:
    let nextReal = real * real - imag * imag + cReal
    imag = 2'f32 * real * imag + cImag
    real = nextReal
    if real * real + imag * imag > 1000'f32:
      return 0'u8
  1'u8

proc fractalKernel(output: pointer; julia: bool; cReal, cImag: cfloat) {.hippoGlobal.} =
  ## Render one pixel from either a varying c or a varying initial z.
  let index = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)
  if index >= Dim * Dim:
    return
  let
    x = planeCoordinate(index mod Dim)
    y = planeCoordinate(index div Dim)
    value = if julia: inSet(x, y, cReal, cImag) else: inSet(0, 0, x, y)
    pixels = cast[ptr UncheckedArray[uint8]](output)
  pixels[index * 4] = 255'u8 * value
  pixels[index * 4 + 1] = 0
  pixels[index * 4 + 2] = 0
  pixels[index * 4 + 3] = 255

proc renderFractal(image: Image; buffer: GpuRef; julia: bool; cReal, cImag: cfloat) =
  ## Render into the reusable device buffer and read the image back.
  const blocks = (uint32(Dim * Dim) + BlockSize - 1) div BlockSize
  var
    juliaArg = julia
    realArg = cReal
    imagArg = cImag
  hippoLaunchKernel(fractalKernel, gridDim = newDim3(blocks),
    blockDim = newDim3(BlockSize), args = hippoArgs(buffer.p, juliaArg, realArg, imagArg))
  hippoSynchronize()
  hippoMemcpy(addr image.data[0], buffer, image.data.len * sizeof(ColorRGBX),
    HippoMemcpyDeviceToHost)

proc panelSide(size: IVec2): int =
  ## Give the two panels equal square viewports inside the current window.
  min(size.x.int div 2, size.y.int)

proc main() =
  ## Show the Mandelbrot set and update the Julia preview on left clicks and drags.
  let
    mandelbrot = newImage(Dim, Dim)
    julia = newImage(Dim, Dim)
    buffer = hippoMalloc(mandelbrot.data.len * sizeof(ColorRGBX))
    window = newWindow("Mandelbrot and Julia (click or drag the left panel)", ivec2(Dim, Dim div 2))
  makeContextCurrent(window)
  loadExtensions()
  let renderer = newBoxy()
  var
    selectedReal = -0.8'f32
    selectedImag = 0.156'f32
    renderJulia = true
    dragging = false

  proc selectPoint(x, y, side: int) =
    ## Map a left-panel pixel to the complex plane and queue a Julia redraw when it changes.
    let
      nextReal = planeCoordinate(x * Dim div side)
      nextImag = planeCoordinate(y * Dim div side)
    if nextReal != selectedReal or nextImag != selectedImag:
      selectedReal = nextReal
      selectedImag = nextImag
      renderJulia = true

  renderFractal(mandelbrot, buffer, false, 0, 0)
  mandelbrot.writeFile("mandlebrot.png")
  renderer.addImage("mandelbrot", mandelbrot)

  window.onButtonPress = proc(button: Button) =
    if button != MouseLeft:
      return
    let
      side = panelSide(window.size)
      pos = window.mousePos
    if side > 0 and pos.x >= 0 and pos.y >= 0 and pos.x < side and pos.y < side:
      dragging = true
      selectPoint(pos.x.int, pos.y.int, side)

  window.onButtonRelease = proc(button: Button) =
    if button == MouseLeft:
      dragging = false

  window.onMouseMove = proc() =
    if not dragging:
      return
    if not window.buttonDown[MouseLeft]:
      dragging = false
      return
    let side = panelSide(window.size)
    if side > 0:
      let pos = window.mousePos
      selectPoint(clamp(pos.x.int, 0, side - 1), clamp(pos.y.int, 0, side - 1), side)

  while not window.closeRequested:
    pollEvents()
    let side = panelSide(window.size)
    if side == 0:
      continue
    if renderJulia:
      renderFractal(julia, buffer, true, selectedReal, selectedImag)
      renderer.addImage("julia", julia)
      renderJulia = false
    let panelSize = vec2(side.float32, side.float32)
    renderer.beginFrame(window.size)
    renderer.drawImage("mandelbrot", rect = rect(vec2(0, 0), panelSize))
    renderer.drawImage("julia", rect = rect(vec2(side.float32, 0), panelSize))
    renderer.endFrame()
    window.swapBuffers()
  window.onButtonPress = nil
  window.onButtonRelease = nil
  window.onMouseMove = nil
  window.close()

when isMainModule:
  main()
