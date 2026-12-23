# Source with SCRATCH and RESULTS set. Keep driver-matched EGL libraries private to this capture.
nvidia_egl_loads() {
    python3 -c 'import ctypes; ctypes.CDLL("libEGL.so.1"); ctypes.CDLL("libEGL_nvidia.so.0")' 2>/dev/null
}

if ! nvidia_egl_loads; then
    driver=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=driver_version --format=csv,noheader)
    debs="$SCRATCH/egl/packages"
    runtime="$SCRATCH/egl/runtime"
    mkdir -p "$debs" "$runtime"
    for cmd in apt-cache apt-get dpkg-deb; do
        command -v "$cmd" >/dev/null || { echo "Install the NVIDIA EGL runtime for driver $driver on this image."; exit 1; }
    done
    gl_package=
    for pkg in "libnvidia-gl-${driver%%.*}-server" "libnvidia-gl-${driver%%.*}"; do
        ver=$(apt-cache madison "$pkg" | awk -v driver="$driver-" 'index($3,driver)==1 {print $3; exit}')
        if [[ -n $ver ]]; then gl_package="$pkg=$ver"; break; fi
    done
    [[ -n $gl_package ]] || { echo "No APT NVIDIA EGL package for driver $driver. Select a graphics-enabled image."; exit 1; }
    (
        cd "$debs"
        apt-get download libegl1 "$gl_package"
        sha256sum ./*.deb > "$RESULTS/egl_packages.sha256"
        for deb in ./*.deb; do dpkg-deb -x "$deb" "$runtime"; done
    )
    export LD_LIBRARY_PATH="$runtime/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export __EGL_VENDOR_LIBRARY_FILENAMES="$runtime/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
    nvidia_egl_loads || { echo "EGL could not load with $gl_package"; exit 1; }
fi
