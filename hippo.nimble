version     = "0.19.0"
author      = "Andrew Brower"
description = "HIP library for Nim"
license     = "MIT"

srcDir = "src"

requires "nim >= 2.1.9"


task test, "Run all tests":
  # default is currently HIP_CPU for being easy to test and accurate
  exec "set -e; for f in tests/test*.nim; do nim cpp -r $f; done"


task test_amd, "Run all tests with AMD HIP":
  exec "set -e; for f in tests/test*.nim; do nim cpp --cc:hipcc --define:'useMalloc' --define:'HippoRuntime:HIP' -r $f; done"

task test_cuda, "Run all tests with CUDA":
  exec "set -e; for f in tests/test*.nim; do nim cpp --cc:nvcc --define:'useMalloc' --define:'HippoRuntime:CUDA' -r $f; done"

task test_hip_nvidia, "Run all tests with HIP targeting NVIDIA":
  exec "set -e; export HIP_PLATFORM=nvidia; for f in tests/test*.nim; do nim cpp --cc:nvcc --nvcc.cpp.exe:hipcc --nvcc.cpp.linkerexe:hipcc --define:'useMalloc' --define:'HippoRuntime:HIP' --define:'HippoPlatform:nvidia' -r $f; done"

task test_chipstar, "Run portable HIP smoke tests through chipStar":
  if getEnv("HIP_PLATFORM") != "spirv":
    quit("Run this task in nix develop .#chipstar (or set up chipStar's hipcc and HIP_PLATFORM=spirv).")
  for name in ["vector_sum", "block_thread_indices", "3d_dimensions",
               "memory_operations", "shared_memory", "shared_memory_scope", "dynamic_shared"]:
    exec "nim cpp --cc:hipcc -d:useMalloc -d:HippoRuntime:HIP -r tests/test_" & name & ".nim"

task test_hip_cpu, "Run all tests with HIP-CPU backend":
  # explicit hip_cpu test in case we ever change the default for our tests
  exec "set -e; for f in tests/test*.nim; do nim cpp --define:'HippoRuntime:HIP_CPU' -r $f; done"

task test_simple, "Run all tests with Simple backend (threads enabled)":
  # Exercise bounded CPU workers, including concurrent lanes within one block.
  exec "set -e; for f in tests/test*.nim; do nim cpp --threads:on --define:'HippoRuntime:SIMPLE' -r $f; done"

task test_simple_no_threads, "Run all tests with Simple backend (threads disabled)":
  # "simple with threads off" means we are using the Hippo backend to run kernels on CPU using a single cpu thread.
  # we run many many gpu threads on top of a single cpu thread.
  exec "set -e; for f in tests/test*.nim; do nim cpp --threads:off --define:'HippoRuntime:SIMPLE' -r $f; done"

task bench_simple, "Measure cold and warmed SIMPLE kernel launches":
  exec "nim cpp --threads:on -d:release --define:'HippoRuntime:SIMPLE' -r tests/bench_simple_launches.nim"
