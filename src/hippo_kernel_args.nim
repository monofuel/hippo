proc kernelArgumentAddresses[Args: tuple](values: var Args): auto =
  ## Get pointer slots for a tuple that remains alive at the launch site.
  const count = block:
    var
      sample: Args
      count = 0
    for _ in fields(sample):
      inc count
    count
  var
    addresses: array[count, pointer]
    index = 0
  for value in fields(values):
    addresses[index] = addr value
    inc index
  addresses

template withKernelArgumentAddresses*(args, parameters, launch: untyped) =
  ## Keep the values and their address array together until the launch returns.
  block:
    when typeof(args) is tuple:
      var values = args
      var addresses = kernelArgumentAddresses(values)
    else:
      var addresses = args
    let parameters: ptr pointer =
      when typeof(addresses) is array:
        when addresses.len == 0: nil
        else: cast[ptr pointer](addr addresses[low(addresses)])
      else:
        if addresses.len == 0: nil
        else: cast[ptr pointer](addr addresses[0])
    launch
