{
  description = "Hippo development environments";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config.allowUnfree = true;
      };
      guiInputs = with pkgs; [
        libGL libGLU mesa libx11 libxext libxcursor libxrandr libxi
      ];
      commonInputs = guiInputs ++ (with pkgs; [ nim nim-atlas nimble tbb ]);
      chipstar = pkgs.callPackage ./nix/chipstar.nix {};
      # CLR supplies hipcc and its setup hook exports HIP_PATH, HIP_CLANG_PATH
      # and HIP_DEVICE_LIB_PATH for the matching compiler and device libraries.
      amdInputs = [ pkgs.rocmPackages.clr ];
      amdLibraries = with pkgs.rocmPackages; [ clr rocm-runtime ];
      cudaInputs = with pkgs; [
        cudatoolkit cudaPackages.cuda_nvcc cudaPackages.cuda_cudart
        linuxPackages.nvidia_x11
      ];
      cudaLibraries = with pkgs; [
        cudatoolkit cudaPackages.cuda_cudart linuxPackages.nvidia_x11
      ];
      cudaSetup = ''
        export CUDA_PATH=${pkgs.cudatoolkit}
      '';
      mkDevShell = { inputs ? [], libraries ? [], setup ? "", message }:
        pkgs.mkShell {
          buildInputs = commonInputs ++ inputs;
          shellHook = ''
            export LD_LIBRARY_PATH=${pkgs.lib.makeLibraryPath (guiInputs ++ libraries)}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
            ${setup}
            echo "${message}"
          '';
        };
    in
    {
      packages.${system} = { inherit chipstar; };

      devShells.${system} = {
        default = self.devShells.${system}.basic;

        all = mkDevShell {
          inputs = amdInputs ++ cudaInputs;
          libraries = amdLibraries ++ cudaLibraries;
          setup = cudaSetup;
          message = "⚡ AMD HIP ${pkgs.rocmPackages.clr.version} + CUDA development environment ready";
        };

        nvidia = mkDevShell {
          inputs = cudaInputs;
          libraries = cudaLibraries;
          setup = cudaSetup;
          message = "🚀 NVIDIA/CUDA development environment ready";
        };

        amd = mkDevShell {
          inputs = amdInputs;
          libraries = amdLibraries;
          message = "🔥 AMD HIP ${pkgs.rocmPackages.clr.version} development environment ready";
        };

        chipstar = (mkDevShell {
          inputs = [ chipstar pkgs.pocl pkgs.clinfo ];
          setup = ''
            export HIP_PATH=${chipstar}
            export HIP_PLATFORM=spirv
            unset HIP_CLANG_PATH
            export OCL_ICD_VENDORS="''${OCL_ICD_VENDORS:-${pkgs.pocl}/etc/OpenCL/vendors}"
            export CHIP_BE="''${CHIP_BE:-opencl}"
            if [ -z "''${CHIP_PLATFORM:-}''${CHIP_DEVICE:-}" ]; then
              export CHIP_DEVICE_TYPE="''${CHIP_DEVICE_TYPE:-pocl}"
            fi
          '';
          message = "chipStar OpenCL development environment ready";
        }).overrideAttrs {
          # hipcc compiles device code using the shell's Clang wrapper flags.
          hardeningDisable = [ "zerocallusedregs" ];
        };

        # This shell adds no GPU SDK; use amd or nvidia for a managed toolchain.
        basic = mkDevShell {
          message = "⚡ Basic Nim development environment ready";
        };
      };
    };
}
