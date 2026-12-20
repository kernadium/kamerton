# CPU-only Fedora 45 system preparation for Kamerton.
# Contains system packages, pinned native toolchains, and telemetry-off settings only;
# no repository files, caches, or prebuilt Kamerton artifacts are baked into this image.
#
# Base image note: FROM uses the fedora:45 tag (unpinned digest) so rebuilds track current
# Fedora 45 security patches by design.
# Host C compiler note: dnf installs Fedora's distro gcc package; if Fedora updates gcc outside
# spec/quality-gates.json's Mojo CPU-route host cc range, doctor --engine mojo --route cpu
# reports the cc version mismatch.
# Browser floor & headless note: the minimum browser major version lives solely in
# spec/quality-gates.json (not hardcoded here). Image build checks only that
# chromium-browser --version succeeds; image verification checks the rule-derived floor
# and headless DOM launch against the mounted checkout (run under --network=none to confirm
# no network traffic is needed).
#
# Build:
#   podman build -f containers/fedora-45-cpu.Containerfile -t kamerton-fedora-45-cpu .

FROM registry.fedoraproject.org/fedora:45

ARG PYTHON_MINOR=3.14
ARG PYTHON_VERSION=3.14.10
ARG UV_VERSION=0.13.15
ARG UV_SHA256=0bfe1e1319fcf977189b2cae1e39de6525f9412714a580b5c6d209d03e7dceab
ARG NODE_VERSION=26.14.0
ARG NODE_SHA256=9d71dc178e15eb59247e7acfc863b1ad501d0c8feffbec81ff775d43cfb0e8f1
ARG DOTNET_SDK_VERSION=11.0.100
ARG DOTNET_SDK_SHA512=1bec9cca2ec689b1e80245b84f2b53c9441d1aa6daccf2ceb27490768bffa95954fa585bd275def31069d874d543d9ba9e6591fe9ade2dbd9f34ec5c0fd0050c
ARG RUSTUP_VERSION=1.29.3
ARG RUSTUP_INIT_SHA256=b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55
ARG RUST_VERSION=1.100.1
ARG JULIA_VERSION=1.13.4
ARG JULIA_SHA256=cf1658f13b91facccd57d41464d7125a0e48a1d24f49062d71532d04d4ec4130
ARG MAX_VERSION=26.7.0
ARG MOJO_VERSION=1.2.0
ARG MOJO_BUILD_VERSION="Mojo 1.2.0 (2016d0cd)"
ARG MBLACK_VERSION=26.7.0
ARG MBLACK_CLI_VERSION=0.2.dev2

# Verified telemetry opt-out switches for all included toolchains.
ENV DOTNET_CLI_TELEMETRY_OPTOUT=1 \
    DOTNET_SDK_VULNERABILITY_CHECK_DISABLE=true \
    DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE=true \
    DOTNET_SKIP_FIRST_TIME_EXPERIENCE=1 \
    ORT_DISABLE_TELEMETRY=1 \
    MODULAR_TELEMETRY_ENABLED=false \
    MAX_SERVE_DISABLE_TELEMETRY=1 \
    JULIA_PKG_SERVER="" \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PATH="/usr/local/bin:/root/.cargo/bin:/usr/sbin:/usr/bin:/sbin:/bin"

# 1. Base OS tools, explicit python3 for ./kamerton, C compiler, JDK,
#    and native Fedora Chromium (/usr/bin/chromium-browser).
RUN dnf install -y --setopt=install_weak_deps=False \
        ca-certificates \
        chromium \
        curl \
        findutils \
        gcc \
        git \
        gzip \
        java-25-openjdk-headless \
        libatomic \
        libicu \
        make \
        procps-ng \
        python3 \
        tar \
        which \
        xz \
        zlib-ng-compat \
    && dnf clean all

# 2. Pinned uv release tarball verified against its published SHA-256 digest, providing
#    the pinned Python release via UV_PYTHON_INSTALL_DIR ahead of distro /usr/bin.
RUN set -eu \
    && tmpdir="$(mktemp -d)" \
    && trap 'rm -rf "$tmpdir"' EXIT \
    && tarball="uv-x86_64-unknown-linux-gnu.tar.gz" \
    && curl -fsSL "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/${tarball}" \
        -o "${tmpdir}/${tarball}" \
    && printf '%s  %s\n' "${UV_SHA256}" "${tmpdir}/${tarball}" > "${tmpdir}/uv.sha256" \
    && sha256sum --check "${tmpdir}/uv.sha256" \
    && tar -xzf "${tmpdir}/${tarball}" -C "${tmpdir}" \
    && install -m 0755 "${tmpdir}/uv-x86_64-unknown-linux-gnu/uv" /usr/local/bin/uv \
    && UV_PYTHON_INSTALL_DIR=/opt/python uv python install "${PYTHON_VERSION}" \
    && py_bin="$(UV_PYTHON_INSTALL_DIR=/opt/python uv python find --managed-python "${PYTHON_VERSION}")" \
    && test -x "$py_bin" \
    && test "$("$py_bin" --version)" = "Python ${PYTHON_VERSION}" \
    && ln -sf "$py_bin" "/usr/local/bin/python${PYTHON_MINOR}"

# 3. Pinned Node.js (with npm) verified against the Containerfile-pinned SHA-256 digest.
RUN set -eu \
    && tmpdir="$(mktemp -d)" \
    && trap 'rm -rf "$tmpdir"' EXIT \
    && tarball="node-v${NODE_VERSION}-linux-x64.tar.xz" \
    && curl -fsSL "https://nodejs.org/dist/v${NODE_VERSION}/${tarball}" -o "${tmpdir}/${tarball}" \
    && printf '%s  %s\n' "${NODE_SHA256}" "${tmpdir}/${tarball}" > "${tmpdir}/node.sha256" \
    && sha256sum --check "${tmpdir}/node.sha256" \
    && tar -xJf "${tmpdir}/${tarball}" -C /usr/local --strip-components=1

# 4. Pinned .NET SDK tarball verified against Microsoft's published SHA-512 digest.
RUN set -eu \
    && tmpdir="$(mktemp -d)" \
    && trap 'rm -rf "$tmpdir"' EXIT \
    && tarball="dotnet-sdk-${DOTNET_SDK_VERSION}-linux-x64.tar.gz" \
    && curl -fsSL "https://builds.dotnet.microsoft.com/dotnet/Sdk/${DOTNET_SDK_VERSION}/${tarball}" \
        -o "${tmpdir}/${tarball}" \
    && printf '%s  %s\n' "${DOTNET_SDK_SHA512}" "${tmpdir}/${tarball}" > "${tmpdir}/dotnet.sha512" \
    && sha512sum --check "${tmpdir}/dotnet.sha512" \
    && mkdir -p /usr/local/share/dotnet \
    && tar -xzf "${tmpdir}/${tarball}" -C /usr/local/share/dotnet \
    && ln -sf /usr/local/share/dotnet/dotnet /usr/local/bin/dotnet \
    && mkdir -p /etc/dotnet \
    && printf '/usr/local/share/dotnet\n' > /etc/dotnet/install_location

# 5. Pinned rustup-init archive verified against its published SHA-256 digest, installing
#    the pinned Rust toolchain into standard default $HOME/.cargo and $HOME/.rustup.
RUN set -eu \
    && tmpdir="$(mktemp -d)" \
    && trap 'rm -rf "$tmpdir"' EXIT \
    && curl --proto '=https' --tlsv1.2 -fsSL \
        "https://static.rust-lang.org/rustup/archive/${RUSTUP_VERSION}/x86_64-unknown-linux-gnu/rustup-init" \
        -o "${tmpdir}/rustup-init" \
    && printf '%s  %s\n' "${RUSTUP_INIT_SHA256}" "${tmpdir}/rustup-init" > "${tmpdir}/rustup.sha256" \
    && sha256sum --check "${tmpdir}/rustup.sha256" \
    && chmod 0755 "${tmpdir}/rustup-init" \
    && "${tmpdir}/rustup-init" -y --no-modify-path --profile minimal --default-toolchain "${RUST_VERSION}" \
    && /root/.cargo/bin/rustup component add --toolchain "${RUST_VERSION}" clippy rustfmt \
    && /root/.cargo/bin/rustup target add --toolchain "${RUST_VERSION}" \
        x86_64-unknown-linux-gnu wasm32-unknown-unknown

# 6. Pinned Julia tarball verified against the Containerfile-pinned SHA-256 digest.
RUN set -eu \
    && tmpdir="$(mktemp -d)" \
    && trap 'rm -rf "$tmpdir"' EXIT \
    && julia_minor="${JULIA_VERSION%.*}" \
    && tarball="julia-${JULIA_VERSION}-linux-x86_64.tar.gz" \
    && base_url="https://julialang-s3.julialang.org/bin/linux/x64/${julia_minor}" \
    && curl -fsSL "${base_url}/${tarball}" -o "${tmpdir}/${tarball}" \
    && printf '%s  %s\n' "${JULIA_SHA256}" "${tmpdir}/${tarball}" > "${tmpdir}/julia.sha256" \
    && sha256sum --check "${tmpdir}/julia.sha256" \
    && mkdir -p /opt/julia \
    && tar -xzf "${tmpdir}/${tarball}" -C /opt/julia --strip-components=1 \
    && ln -sf /opt/julia/bin/julia /usr/local/bin/julia

# 7. Hash-locked Modular MAX, Mojo, and mblack installed into a dedicated venv (--require-hashes).
RUN set -eu \
    && tmpdir="$(mktemp -d)" \
    && trap 'rm -rf "$tmpdir"' EXIT \
    && "python${PYTHON_MINOR}" -m venv /opt/venvs/mojo \
    && printf '%s\n' \
        "click==8.5.1 --hash=sha256:8bb5376d2006950386f8c6427613334a2acadc5f559cb80e638d00b4df957e37" \
        "exceptiongroup==1.3.2 --hash=sha256:41c6a70dfec22050d3d8b43386b059a4dc0bca3f3d40a40971cb206fff1785af" \
        "markdown-it-py==4.3.0 --hash=sha256:7aa1511a46c39138de78d9eba92ce47e63124d8003fc98b3a351909e04239efa" \
        "max==${MAX_VERSION} --hash=sha256:3f07d019bc3fa9fea3d74ce763a151b4dcc60201e9689f42cb618c20f119d747" \
        "max-core==${MAX_VERSION} --hash=sha256:59bd4c95b0e41ae1f006f65ab6e6270413b84a673b9ffc7fb6849eaf67c4119a" \
        "max-mojo-libs==${MAX_VERSION} --hash=sha256:c9eeaef01a19565b8467da9c6b7cd57fa787759ce5954140b0e031d095c630b9" \
        "max-shmem-libs==${MAX_VERSION} --hash=sha256:73a2108a76974eb75b061a27b793343a0fdafeca620fe548933b09797b48a6b4" \
        "mblack==${MBLACK_VERSION} --hash=sha256:a7dcf3cf1a8439bacd0fc692eb75783b8fd315fcfd5260e0f74e8e5ba77e5133" \
        "mdurl==0.1.2 --hash=sha256:84008a41e51615a49fc9966191ff91509e3c40b939176e643fd50a5c2196b8f8" \
        "mojo==${MOJO_VERSION} --hash=sha256:92e21c709072e1443b81709635583c62e17c1b32e34f0e6a89e5e8b47f9352f9" \
        "mojo-compiler==${MOJO_VERSION} --hash=sha256:3ee34a3b26c6cccaa9523a0e8db8f67bea954497d782d97c9e61c3c4ecbdac7b" \
        "mojo-compiler-mojo-libs==${MOJO_VERSION} --hash=sha256:3d631f7e798c11d0029c4a892ebae1f5742751fac0c526af74b45a8ae07c3acb" \
        "mojo-lldb-libs==${MOJO_VERSION} --hash=sha256:25b9f186eef9e50d0d331b2e9666b0d550cd277f62223979bd025a8f8b90efca" \
        "msgspec==0.23.0 --hash=sha256:9d6df6890bc48a2359172ba38dcdd2a8f4a53013bc68a0a6495f8b3c3d4e4024" \
        "mypy-extensions==1.2.0 --hash=sha256:993e7a20aa5671eb41a7132cf555af30062da99729601601b9a8382b11cae768" \
        "numpy==2.5.5 --hash=sha256:c48960d420e90cf305cb1fde0d4e6082cc90512cda87a9acf0b6e04e91cf4abe" \
        "pathspec==1.1.1 --hash=sha256:a00ce642f577bf7f473932318056212bc4f8bfdf53128c78bbd5af0b9b20b189" \
        "platformdirs==4.14.9 --hash=sha256:d0d3a23e7ff282cfa94b77f5a22b81030dcb68ba0430f90c74f4bd8d090782ea" \
        "psutil==7.2.2 --hash=sha256:076a2d2f923fd4821644f5ba89f059523da90dc9014e85f8e45a5774ca5bc6f9" \
        "pygments==2.21.0 --hash=sha256:2363c69b61c4a97c838da3b130dcd6468f4848992b21a82f2a63ec34377137d9" \
        "rich==15.0.0 --hash=sha256:33bd4ef74232fb73fe9279a257718407f169c09b78a87ad3d296f548e27de0bb" \
        "taskgroup==0.2.2 --hash=sha256:e2c53121609f4ae97303e9ea1524304b4de6faf9eb2c9280c7f87976479a52fb" \
        "typing-extensions==4.16.0 --hash=sha256:481caa481374e813c1b176ada14e97f1f67a4539ce9cfeb3f350d78d6370c2e8" \
        > "${tmpdir}/mojo.lock.txt" \
    && /opt/venvs/mojo/bin/python -m pip install --no-cache-dir --require-hashes --no-deps --only-binary=:all: \
        -r "${tmpdir}/mojo.lock.txt" \
    && /opt/venvs/mojo/bin/python -m pip check \
    && ln -sf /opt/venvs/mojo/bin/mojo /usr/local/bin/mojo \
    && ln -sf /opt/venvs/mojo/bin/mblack /usr/local/bin/mblack

# 8. Fail-closed in-image verification of installed toolchain versions, MAX package versions,
#    Rust inventory, and browser presence (rule-derived browser floor and headless launch
#    run in the isolated offline test phase against the mounted checkout).
RUN set -eu \
    && tmpdir="$(mktemp -d)" \
    && trap 'rm -rf "$tmpdir"' EXIT \
    && python3 --version >/dev/null \
    && test "$(command -v "python${PYTHON_MINOR}")" = "/usr/local/bin/python${PYTHON_MINOR}" \
    && test "$("python${PYTHON_MINOR}" --version)" = "Python ${PYTHON_VERSION}" \
    && test "$(node --version)" = "v${NODE_VERSION}" \
    && test "$(dotnet --version)" = "${DOTNET_SDK_VERSION}" \
    && test "$(cat /etc/dotnet/install_location)" = "/usr/local/share/dotnet" \
    && rustc_ver="$(rustc "+${RUST_VERSION}" --version)" \
    && case "$rustc_ver" in "rustc ${RUST_VERSION} "*) ;; *) echo "rustc mismatch: $rustc_ver" >&2; exit 1 ;; esac \
    && rustup component list --installed --toolchain "${RUST_VERSION}" > "${tmpdir}/components.txt" \
    && grep -q '^clippy' "${tmpdir}/components.txt" \
    && grep -q '^rustfmt' "${tmpdir}/components.txt" \
    && rustup target list --installed --toolchain "${RUST_VERSION}" > "${tmpdir}/targets.txt" \
    && grep -qx 'x86_64-unknown-linux-gnu' "${tmpdir}/targets.txt" \
    && grep -qx 'wasm32-unknown-unknown' "${tmpdir}/targets.txt" \
    && test "$(julia --version)" = "julia version ${JULIA_VERSION}" \
    && test "$(mojo --version)" = "${MOJO_BUILD_VERSION}" \
    && mblack_cli="$(mblack --version)" \
    && python3 -c 'import re, sys; assert re.search(rf"(?<![0-9A-Za-z._-]){re.escape(sys.argv[1])}(?![0-9A-Za-z._-])", sys.argv[2]), sys.argv[2]' "${MBLACK_CLI_VERSION}" "$mblack_cli" \
    && /opt/venvs/mojo/bin/python -c 'from importlib.metadata import version; import sys; assert version("max") == sys.argv[1] and version("max-mojo-libs") == sys.argv[1] and version("max-core") == sys.argv[1] and version("mblack") == sys.argv[2]' "${MAX_VERSION}" "${MBLACK_VERSION}" \
    && browser_ver="$(chromium-browser --version)" \
    && test -n "$browser_ver" \
    && npm --version >/dev/null \
    && gcc --version >/dev/null \
    && java -version >/dev/null 2>&1 \
    && make --version >/dev/null \
    && git --version >/dev/null

WORKDIR /workspace
