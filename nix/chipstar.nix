{
  lib,
  stdenv,
  fetchFromGitHub,
  symlinkJoin,
  writeShellScriptBin,
  llvmPackages_22,
  cmake,
  makeWrapper,
  ninja,
  which,
  xxd,
  python3,
  opencl-headers,
  ocl-icd,
  spirv-headers,
  spirv-llvm-translator,
  spirv-tools,
  zlib,
}:

let
  inherit (llvmPackages_22) clang llvm bintools;
  llvmSpirv = spirv-llvm-translator.override { inherit llvm; };
  # Match chipStar's LLVM 22 HIPSPV driver patch without rebuilding Clang.
  # Stock Clang enables untyped pointers, which PoCL 7.1 cannot parse here.
  chipstarSpirv = writeShellScriptBin "llvm-spirv" ''
    args=()
    for arg in "$@"; do
      case "$arg" in
        --spirv-max-version=1.1) arg=--spirv-max-version=1.2 ;;
        --spirv-ext=+all)
          arg=--spirv-ext=-all,+SPV_INTEL_function_pointers,+SPV_INTEL_subgroups,+SPV_EXT_shader_atomic_float_add,+SPV_EXT_relaxed_printf_string_address_space
          ;;
      esac
      args+=("$arg")
    done
    exec ${llvmSpirv}/bin/llvm-spirv "''${args[@]}"
  '';
  # chipStar looks for Clang, LLVM tools and CMake configs under one prefix.
  toolchain = symlinkJoin {
    name = "chipstar-llvm-${llvm.version}";
    paths = [ clang clang.cc clang.cc.dev llvm llvm.dev bintools chipstarSpirv ];
  };
in
stdenv.mkDerivation {
  pname = "chipstar";
  version = "1.3.0-unstable-2026-12-07";

  src = fetchFromGitHub {
    owner = "CHIP-SPV";
    repo = "chipStar";
    rev = "6bae3d959d0b8fbfba335ac68981b7cf042bb2b4";
    fetchSubmodules = true;
    hash = "sha256-A8UoVR2xA+vuDhID4lmoM47/sGBv0uZzrO6SXFdDbm0=";
  };

  nativeBuildInputs = [
    cmake makeWrapper ninja which xxd
    (python3.withPackages (ps: [ ps.pyyaml ]))
    toolchain
  ];
  buildInputs = [ opencl-headers ocl-icd spirv-headers spirv-tools zlib ];
  # Clang rejects this host-only flag when building SPIR-V device bitcode.
  hardeningDisable = [ "zerocallusedregs" ];

  postPatch = ''
    patchShebangs --build scripts
    # llvm-config reports the split LLVM dev output. Use the joined prefix.
    substituteInPlace cmake/FindLLVM.cmake \
      --replace-fail 'OUTPUT_VARIABLE CLANG_ROOT_PATH' 'OUTPUT_VARIABLE LLVM_OBJ_ROOT'
    # The Clang wrapper also passes host flags that device-only builds ignore.
    substituteInPlace bitcode/ROCm-Device-Libs/cmake/OCL.cmake \
      --replace-fail '-Werror -Wno-error=atomic-alignment' \
                     '-Werror -Wno-error=atomic-alignment -Wno-unused-command-line-argument'
  '';

  cmakeFlags = [
    "-DLLVM_CONFIG_BIN=${toolchain}/bin/llvm-config"
    "-DCLANG_ROOT_PATH=${toolchain}"
    "-DCMAKE_C_COMPILER_PATH=${toolchain}/bin/clang"
    "-DCMAKE_CXX_COMPILER_PATH=${toolchain}/bin/clang++"
    "-DCLANG_OFFLOAD_BUNDLER=${toolchain}/bin/clang-offload-bundler"
    "-DCHIP_LLVM_USE_INTERGRATED_SPIRV=OFF"
    # Omit CrossWorkgroup program-scope globals so Mesa Rusticl (radeonsi) can
    # compile chipStar SPIR-V modules without failing in spirv_to_nir.
    "-DCHIP_ENABLE_DEVICE_PROGRAM_SCOPE_GLOBALS=OFF"
    "-DOpenCL_LIBRARY=${lib.getLib ocl-icd}/lib/libOpenCL.so"
    "-DCHIP_BUILD_TESTS=OFF"
    "-DCHIP_BUILD_SAMPLES=OFF"
  ];

  postFixup = ''
    wrapProgram "$out/bin/hipcc" --prefix PATH : ${toolchain}/bin
  '';

  meta = {
    description = "HIP compiler and runtime for SPIR-V devices";
    homepage = "https://github.com/CHIP-SPV/chipStar";
    license = lib.licenses.mit;
    platforms = lib.platforms.linux;
  };
}
