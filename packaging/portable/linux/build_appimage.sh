#!/usr/bin/env bash
# Builds the maxATAC-v2 AppImage (one executable file with Python, maxATAC-v2 and the tools it calls).
#
#   packaging/portable/linux/build_appimage.sh <tag> [output directory]
#
#   <tag>   release tag to package, e.g. v2.0.0rc4 (the code is cloned from GitHub at this tag, not taken from
#           the local checkout)
#   output  default: ./appimage_out (next to where you run the script). The AppImage is written as
#           maxatac-<version>-x86_64.AppImage
#
# Needs Docker. The build runs in a manylinux_2_28 container (AlmaLinux 8, glibc 2.28), so the AppImage runs on
# Linux systems with glibc 2.28 or newer (Debian 10, Ubuntu 18.10, RHEL 8 and later). It is large (about 700 MB,
# mostly TensorFlow) and the build takes about 15 minutes.
#
# Package versions: if the release has a constraints-py3.11.txt (the versions its end-to-end test passed with,
# see .github/workflows/release.yml) the AppImage is built with it; otherwise the newest versions are used.
#
# Settings (environment variables, all optional):
#   MAXATAC_REPO     default https://github.com/MiraldiLab/maxATAC.git
#   PYTHON_VERSION   default 3.11.17: three digits, a version in https://github.com/niess/python-appimage/releases
#   BUILD_IMAGE      default quay.io/pypa/manylinux_2_28_x86_64

set -euo pipefail

TAG="${1:?usage: build_appimage.sh <tag> [output directory]  (for example v2.0.0rc4)}"
OUT_DIR="${2:-appimage_out}"

# Git Bash on Windows: give Docker Windows paths (D:/...) and do not let MSYS rewrite the container paths
export MSYS_NO_PATHCONV=1
abspath() { (cd "$1" && { pwd -W 2> /dev/null || pwd; }); }

HERE="$(abspath "$(dirname "${BASH_SOURCE[0]}")")"
mkdir -p "${OUT_DIR}"
OUT_DIR="$(abspath "${OUT_DIR}")"

docker run --rm \
    -v "${HERE}/private:/build:ro" \
    -v "${OUT_DIR}:/out" \
    -e MAXATAC_REPO="${MAXATAC_REPO:-https://github.com/MiraldiLab/maxATAC.git}" \
    -e PYTHON_VERSION="${PYTHON_VERSION:-3.11.17}" \
    "${BUILD_IMAGE:-quay.io/pypa/manylinux_2_28_x86_64}" \
    bash /build/pack_linux.sh "${TAG}"

ls -lh "${OUT_DIR}"
