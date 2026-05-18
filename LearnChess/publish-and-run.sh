#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

LIBTORCH_DIR="${LIBTORCH_DIR:-/home/kacper/libtorch/lib}"

repair_zero_soname() {
	local soname="$1"
	local target="$2"

	if [[ -f "$LIBTORCH_DIR/$soname" && ! -s "$LIBTORCH_DIR/$soname" && -f "$LIBTORCH_DIR/$target" ]]; then
		rm -f "$LIBTORCH_DIR/$soname"
		ln -s "$target" "$LIBTORCH_DIR/$soname"
		echo "Repaired $LIBTORCH_DIR/$soname -> $target"
	fi
}

# Some local libtorch bundles contain empty SONAME placeholder files.
# Replace them with symlinks to the actual libraries so dynamic loading can succeed.
repair_zero_soname libamdhip64.so.6 libamdhip64.so
repair_zero_soname libhipblas.so.2 libhipblas.so
repair_zero_soname libhipsparse.so.1 libhipsparse.so
repair_zero_soname libhipblaslt.so.0 libhipblaslt.so
repair_zero_soname libhipfft.so.0 libhipfft.so
repair_zero_soname libhipsolver.so.0 libhipsolver.so
repair_zero_soname libMIOpen.so.1 libMIOpen.so

echo "Publishing from: $PWD"
dotnet publish -c Release -r linux-x64 --self-contained true

export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
export HSA_OVERRIDE_GFX_VERSION=10.3.0
export AMD_SERIALIZE_KERNEL=3
export HIP_LAUNCH_BLOCKING=1
export ROCBLAS_USE_HIPBLASLT=0

if [[ -d /opt/rocm/lib/rocblas/library ]]; then
	export ROCBLAS_TENSILE_LIBPATH=/opt/rocm/lib/rocblas/library
elif [[ -d /opt/rocm-7.2.3/lib/rocblas/library ]]; then
	export ROCBLAS_TENSILE_LIBPATH=/opt/rocm-7.2.3/lib/rocblas/library
elif [[ -d "$LIBTORCH_DIR/rocblas/library" ]]; then
	export ROCBLAS_TENSILE_LIBPATH="$LIBTORCH_DIR/rocblas/library"
fi

if [[ -d /opt/rocm/lib ]]; then
	export LD_LIBRARY_PATH="/opt/rocm/lib:$LIBTORCH_DIR:${LD_LIBRARY_PATH:-}"
elif [[ -d /opt/rocm-7.2.3/lib ]]; then
	export LD_LIBRARY_PATH="/opt/rocm-7.2.3/lib:$LIBTORCH_DIR:${LD_LIBRARY_PATH:-}"
else
	export LD_LIBRARY_PATH="$LIBTORCH_DIR:${LD_LIBRARY_PATH:-}"
fi

APP="$SCRIPT_DIR/bin/Release/net10.0/linux-x64/publish/LearnChess"

echo "Running: $APP"
echo "LIBTORCH_DIR=$LIBTORCH_DIR"
echo "ROCBLAS_TENSILE_LIBPATH=${ROCBLAS_TENSILE_LIBPATH:-unset}"
exec "$APP" "$@"
