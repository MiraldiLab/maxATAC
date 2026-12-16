#!/usr/bin/env bash
# Runs inside the manylinux_2_28 container started by ../build_appimage.sh: do not run it on your machine.
#   pack_linux.sh <tag>
# Environment: MAXATAC_REPO, PYTHON_VERSION (see build_appimage.sh); the output goes to /out

set -euo pipefail

TAG="$1"
VERSION="${TAG#v}"
SHORT_PYTHON="${PYTHON_VERSION%.*}"            # 3.11.17 -> 3.11
PYTHON_TAG="cp${SHORT_PYTHON/./}"              # 3.11 -> cp311
MANYLINUX="manylinux_2_28"

# Versions of the tools that maxATAC-v2 calls (as in the Dockerfile): maxatac data needs git and wget,
# maxatac prepare needs bedtools, samtools, pigz and bedGraphToBigWig
BEDTOOLS_VERSION=2.30.0                        # the last release with a static binary
SAMTOOLS_VERSION=1.21
PIGZ_VERSION=2.8
GIT_VERSION=2.39.5
WGET_VERSION=1.21.4
UCSC_BUILD=v385
# The version of ushuffle that the Dockerfile and CI build (the PyPI release does not build)
USHUFFLE_SOURCE="git+https://github.com/guma44/ushuffle.git@b54df34f60246ff236ec58bbccb40af3cea608ed"

WORK=/tmp/work
APPDIR="${WORK}/AppDir"
STAGE="${WORK}/stage"
mkdir -p "${WORK}" "${APPDIR}/usr/bin" "${APPDIR}/usr/lib" "${STAGE}"
cd "${WORK}"

echo "==> Packing maxATAC-v2 ${VERSION} with Python ${PYTHON_VERSION}"

echo "==> Build dependencies"
yum install -y --quiet git wget curl file zlib-devel bzip2-devel xz-devel ncurses-devel libcurl-devel openssl-devel

# Copies the shared libraries of the given executables into the AppDir, except the glibc family and the
# libraries every system provides (they must come from the machine that runs the AppImage)
bundle_libs() {
    local bin lib
    for bin in "$@"; do
        { ldd "${bin}" 2> /dev/null || true; } | awk '/=> \// {print $3}' | while read -r lib; do
            case "$(basename "${lib}")" in
                libc.so*|libm.so*|libdl.so*|librt.so*|libpthread.so*|libresolv.so*|libutil.so*|libnsl.so*|libanl.so*|ld-linux*|libnss_*|libcrypt.so*|libGL.so*|libX11.so*) continue ;;
            esac
            cp -nL "${lib}" "${APPDIR}/usr/lib/"
        done
        if ldd "${bin}" 2> /dev/null | grep -q "not found"; then
            echo "ERROR: ${bin} has libraries that are not found:" && ldd "${bin}" | grep "not found" && exit 1
        fi
    done
}

# Installs the files of a tool built with DESTDIR=${STAGE} into the AppDir, then bundles its libraries
install_stage() {
    cp -a "${STAGE}/usr/." "${APPDIR}/usr/"
    rm -rf "${STAGE}/usr"
}

echo "==> Python ${PYTHON_VERSION} (python-appimage)"
PYTHON_APPIMAGE="python${PYTHON_VERSION}-${PYTHON_TAG}-${PYTHON_TAG}-${MANYLINUX}_x86_64.AppImage"
wget -q "https://github.com/niess/python-appimage/releases/download/python${SHORT_PYTHON}/${PYTHON_APPIMAGE}"
chmod +x "${PYTHON_APPIMAGE}"
"./${PYTHON_APPIMAGE}" --appimage-extract > /dev/null
mv squashfs-root python-extracted
rm "${PYTHON_APPIMAGE}"
mv python-extracted/opt "${APPDIR}/"
cp -a python-extracted/usr/bin/. "${APPDIR}/usr/bin/"
cp -a python-extracted/usr/lib/. "${APPDIR}/usr/lib/"
rm -rf python-extracted
PYTHON="${APPDIR}/usr/bin/python${SHORT_PYTHON}"
PYLIB="${APPDIR}/opt/python${SHORT_PYTHON}/lib/python${SHORT_PYTHON}"
"${PYTHON}" --version

echo "==> bedtools (static binary)"
wget -q -O "${APPDIR}/usr/bin/bedtools" \
    "https://github.com/arq5x/bedtools2/releases/download/v${BEDTOOLS_VERSION}/bedtools.static.binary"
chmod +x "${APPDIR}/usr/bin/bedtools"

echo "==> bedGraphToBigWig (UCSC build ${UCSC_BUILD}: the current build needs glibc 2.34, this one 2.17)"
wget -q -O "${APPDIR}/usr/bin/bedGraphToBigWig" "https://hgdownload.soe.ucsc.edu/admin/exe/linux.x86_64.${UCSC_BUILD}/bedGraphToBigWig"
chmod +x "${APPDIR}/usr/bin/bedGraphToBigWig"

echo "==> htslib and samtools ${SAMTOOLS_VERSION}"
wget -q -O - "https://github.com/samtools/htslib/releases/download/${SAMTOOLS_VERSION}/htslib-${SAMTOOLS_VERSION}.tar.bz2" | tar -xj
(cd "htslib-${SAMTOOLS_VERSION}" && ./configure --prefix=/usr --disable-libcurl > /dev/null && make -j"$(nproc)" > /dev/null && make install DESTDIR="${STAGE}" > /dev/null)
wget -q -O - "https://github.com/samtools/samtools/releases/download/${SAMTOOLS_VERSION}/samtools-${SAMTOOLS_VERSION}.tar.bz2" | tar -xj
# samtools is linked with the htslib source tree built above
(cd "samtools-${SAMTOOLS_VERSION}" && ./configure --prefix=/usr --without-curses --with-htslib="${WORK}/htslib-${SAMTOOLS_VERSION}" > /dev/null \
    && make -j"$(nproc)" > /dev/null && make install DESTDIR="${STAGE}" > /dev/null)
install_stage
rm -rf "htslib-${SAMTOOLS_VERSION}" "samtools-${SAMTOOLS_VERSION}"

echo "==> pigz ${PIGZ_VERSION}"
wget -q -O - "https://github.com/madler/pigz/archive/refs/tags/v${PIGZ_VERSION}.tar.gz" | tar -xz
(cd "pigz-${PIGZ_VERSION}" && make -j"$(nproc)" > /dev/null && cp pigz "${APPDIR}/usr/bin/")
rm -rf "pigz-${PIGZ_VERSION}"

echo "==> git ${GIT_VERSION} (maxatac data clones the data repository)"
wget -q -O - "https://www.kernel.org/pub/software/scm/git/git-${GIT_VERSION}.tar.gz" | tar -xz
(cd "git-${GIT_VERSION}" && make -j"$(nproc)" prefix=/usr NO_TCLTK=1 NO_PERL=1 NO_PYTHON=1 NO_GETTEXT=1 NO_EXPAT=1 > /dev/null \
    && make prefix=/usr NO_TCLTK=1 NO_PERL=1 NO_PYTHON=1 NO_GETTEXT=1 NO_EXPAT=1 install DESTDIR="${STAGE}" > /dev/null)
install_stage
rm -rf "git-${GIT_VERSION}"

echo "==> wget ${WGET_VERSION} (maxatac data downloads hg38.2bit)"
wget -q -O - "https://ftp.gnu.org/gnu/wget/wget-${WGET_VERSION}.tar.gz" | tar -xz
(cd "wget-${WGET_VERSION}" && ./configure --prefix=/usr --with-ssl=openssl --without-libpsl --without-libuuid --disable-pcre --disable-pcre2 > /dev/null \
    && make -j"$(nproc)" > /dev/null && make install DESTDIR="${STAGE}" > /dev/null)
install_stage
rm -rf "wget-${WGET_VERSION}"

echo "==> Libraries of the tools"
for tool in bedGraphToBigWig samtools pigz git wget; do
    bundle_libs "${APPDIR}/usr/bin/${tool}"
done
bundle_libs "${APPDIR}/usr/libexec/git-core/git-remote-https"

echo "==> maxatac ${TAG}"
git clone --quiet --depth 1 --branch "${TAG}" "${MAXATAC_REPO}" maxatac_src
# Constraints: the package versions the end-to-end test of this release passed with (a release asset)
CONSTRAINTS=()
if curl -fsSL -o constraints.txt "${MAXATAC_REPO%.git}/releases/download/${TAG}/constraints-py${SHORT_PYTHON}.txt"; then
    echo "Using constraints-py${SHORT_PYTHON}.txt of ${TAG}"
    CONSTRAINTS=(-c "${WORK}/constraints.txt")
else
    echo "WARNING: ${TAG} has no constraints-py${SHORT_PYTHON}.txt: installing the newest package versions"
fi
# setuptools 82 removed pkg_resources, which older dependencies (e.g. TF 2.15-era tensorboard) still import
"${PYTHON}" -m pip install --no-cache-dir --upgrade pip "setuptools<82" wheel "cython<3"
"${PYTHON}" -m pip install --no-cache-dir --no-build-isolation "${USHUFFLE_SOURCE}"
"${PYTHON}" -m pip install --no-cache-dir "${CONSTRAINTS[@]}" ./maxatac_src
rm -rf maxatac_src constraints.txt

# Not needed at run time. The terminal and Tk libraries are also found by the host programs that maxatac runs (bash,
# for maxatac prepare) through LD_LIBRARY_PATH, which then print "no version information available" warnings.
# Done after the pip installs: building ushuffle needs the Python headers
rm -f "${APPDIR}"/usr/lib/{libtinfo,libncursesw,libpanelw,libselinux,libreadline,libtcl,libtk,libXft,libXrender}*
rm -rf "${PYLIB}/tkinter" "${PYLIB}/idlelib" "${PYLIB}/turtledemo" "${PYLIB}/test" "${PYLIB}/lib2to3" "${APPDIR}/opt/python${SHORT_PYTHON}/include"
rm -f "${PYLIB}"/lib-dynload/_tkinter*

echo "==> Checks"
SCRIPTS_DIR="$("${PYTHON}" -c "import sysconfig; print(sysconfig.get_path('scripts'))")"
MAXATAC_SCRIPT="${SCRIPTS_DIR#${APPDIR}/}/maxatac"
test -f "${APPDIR}/${MAXATAC_SCRIPT}" || { echo "ERROR: ${MAXATAC_SCRIPT} was not installed"; exit 1; }
INSTALLED="$("${PYTHON}" -c "from importlib import metadata; print(metadata.version('maxatac'))")"
if [ "${INSTALLED}" != "${VERSION}" ]; then
    echo "ERROR: installed maxatac ${INSTALLED}, expected ${VERSION}"
    exit 1
fi

echo "==> AppRun, desktop file and icon"
# Run the script with the bundled Python: the shebang that pip wrote points into the build container
cat > "${APPDIR}/AppRun" << APPRUN
#!/bin/bash
HERE="\$(dirname "\$(readlink -f "\${0}")")"
export APPDIR="\${HERE}"
export PATH="\${HERE}/usr/bin:\${PATH}"
export LD_LIBRARY_PATH="\${HERE}/usr/lib\${LD_LIBRARY_PATH:+:\${LD_LIBRARY_PATH}}"
# git was built for /usr: point it at the bundled copy
export GIT_EXEC_PATH="\${HERE}/usr/libexec/git-core"
export GIT_TEMPLATE_DIR="\${HERE}/usr/share/git-core/templates"
# git and wget were built for the CA bundle of the build machine: use the one of this machine
for ca in /etc/ssl/certs/ca-certificates.crt /etc/pki/tls/certs/ca-bundle.crt /etc/ssl/ca-bundle.pem /etc/ssl/cert.pem; do
    if [ -r "\${ca}" ]; then
        export SSL_CERT_FILE="\${SSL_CERT_FILE:-\${ca}}"
        export GIT_SSL_CAINFO="\${GIT_SSL_CAINFO:-\${ca}}"
        break
    fi
done
export PYTHONNOUSERSITE=1
exec "\${HERE}/usr/bin/python${SHORT_PYTHON}" "\${HERE}/${MAXATAC_SCRIPT}" "\$@"
APPRUN
chmod +x "${APPDIR}/AppRun"
cp /build/maxatac.desktop /build/maxatac.svg "${APPDIR}/"
ln -sf maxatac.svg "${APPDIR}/.DirIcon"
# AppImages run as other users: every file must be readable (python-appimage leaves some directories at 0700)
chmod -R a+rX "${APPDIR}"

# Smoke test inside the container, with the AppRun of the AppImage
"${APPDIR}/AppRun" -h > /dev/null
"${APPDIR}/AppRun" data -h > /dev/null
for tool in bedtools samtools pigz bedGraphToBigWig git wget; do
    (PATH="${APPDIR}/usr/bin:${PATH}" LD_LIBRARY_PATH="${APPDIR}/usr/lib" GIT_EXEC_PATH="${APPDIR}/usr/libexec/git-core" "${tool}" --version 2>&1 || true) | head -1
done
(cd "${WORK}" && "${APPDIR}/AppRun" -h | head -3) || true

echo "==> AppImage"
wget -q -O appimagetool "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage"
chmod +x appimagetool
ARCH=x86_64 ./appimagetool --appimage-extract-and-run "${APPDIR}" "/out/maxatac-${VERSION}-x86_64.AppImage"
echo "Wrote /out/maxatac-${VERSION}-x86_64.AppImage"
