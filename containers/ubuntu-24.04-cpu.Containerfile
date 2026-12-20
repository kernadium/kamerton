# CPU-only Ubuntu 24.04 system preparation for Kamerton.
# Contains system packages, pinned native toolchains, and telemetry-off settings only;
# no repository files, caches, or prebuilt Kamerton artifacts are baked into this image.
# Building containers/ubuntu-24.04-cpu.Containerfile downloads Google Chrome stable from
# Google's signed apt repository under Google's Chrome Terms of Service.
#
# Base image note: FROM uses the ubuntu:24.04 tag (unpinned digest) so rebuilds track current
# Ubuntu 24.04 LTS security patches by design.
# Host C compiler note: apt installs Ubuntu 24.04's distro gcc (13.3), which satisfies
# spec/quality-gates.json's Mojo CPU-route host cc rule (the mixed route requires an exact pin).
# Browser floor & network isolation note: the minimum browser major version lives solely in
# spec/quality-gates.json (not hardcoded here). Image build verifies only managed policy JSON,
# scoped apt keyring/source cleanup, and google-chrome --version without launching Chrome
# during image build. To verify image checks or browser tests require no network access, run
# them in a container started with --network=none.
#
# Build:
#   podman build -f containers/ubuntu-24.04-cpu.Containerfile -t kamerton-ubuntu-24.04-cpu .

FROM docker.io/library/ubuntu:24.04

ARG PYTHON_MINOR=3.14
ARG PYTHON_VERSION=3.14.10
ARG GOOGLE_CHROME_KEY_FPR=EB4C1BFD4F042F6DDDCCEC917721F63BD38B4796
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
ENV DEBIAN_FRONTEND=noninteractive \
    DOTNET_CLI_TELEMETRY_OPTOUT=1 \
    DOTNET_SDK_VULNERABILITY_CHECK_DISABLE=true \
    DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE=true \
    DOTNET_SKIP_FIRST_TIME_EXPERIENCE=1 \
    ORT_DISABLE_TELEMETRY=1 \
    MODULAR_TELEMETRY_ENABLED=false \
    MAX_SERVE_DISABLE_TELEMETRY=1 \
    JULIA_PKG_SERVER="" \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PATH="/usr/local/bin:/root/.local/bin:/root/.cargo/bin:/usr/sbin:/usr/bin:/sbin:/bin"

# 1. Base OS tools, explicit python3 for ./kamerton, C compiler, JDK (>=17), and minimal libraries.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        findutils \
        gcc \
        git \
        gnupg \
        gzip \
        libatomic1 \
        libc6-dev \
        libicu74 \
        make \
        openjdk-21-jre-headless \
        procps \
        python3 \
        tar \
        xz-utils \
        zlib1g \
    && rm -rf /var/lib/apt/lists/*

# 2. Google Chrome stable from Google's signed apt repository (Ubuntu only).
#    All shell commands stay strictly POSIX (/bin/sh is dash on Ubuntu 24.04).
#    Only the pinned primary key GOOGLE_CHROME_KEY_FPR (and its bound subkeys) is exported
#    into /etc/apt/keyrings/google-chrome.gpg and verified to be the sole primary key before
#    apt-get update runs. After installation, every Google apt source, build-time keyring,
#    trusted.gpg.d key, and daily cron job is removed and audited below (failing closed on
#    inspection errors) so the image retains no Google apt trust.
RUN set -eu \
    && tmpdir="$(mktemp -d)" \
    && trap 'rm -rf "$tmpdir"' EXIT \
    && mkdir -p /etc/apt/keyrings /etc/opt/chrome/policies/managed "${tmpdir}/gnupg" \
    && chmod 0700 "${tmpdir}/gnupg" \
    && curl -fsSL https://dl.google.com/linux/linux_signing_key.pub -o "${tmpdir}/google.pub" \
    && GNUPGHOME="${tmpdir}/gnupg" gpg --batch --import "${tmpdir}/google.pub" \
    && GNUPGHOME="${tmpdir}/gnupg" gpg --batch --export "${GOOGLE_CHROME_KEY_FPR}" \
        > /etc/apt/keyrings/google-chrome.gpg \
    && test -s /etc/apt/keyrings/google-chrome.gpg \
    && chmod 0644 /etc/apt/keyrings/google-chrome.gpg \
    && printf 'Types: deb\nURIs: https://dl.google.com/linux/chrome/deb/\nSuites: stable\nComponents: main\nArchitectures: amd64\nSigned-By: /etc/apt/keyrings/google-chrome.gpg\n' \
        > /etc/apt/sources.list.d/google-chrome.sources \
    && printf '%s\n' \
        'import pathlib, re, subprocess, sys' \
        'mode, expected_fpr = sys.argv[1], sys.argv[2].upper()' \
        'apt_root = pathlib.Path(sys.argv[3]) if len(sys.argv) > 3 else pathlib.Path("/etc/apt")' \
        'keyring = apt_root / "keyrings/google-chrome.gpg"' \
        'fprs_cache = pathlib.Path(sys.argv[0]).parent / "google-chrome-fprs.txt"' \
        'def inspect_keys(path):' \
        '    result = subprocess.run(["gpg", "--show-keys", "--with-colons", str(path)], capture_output=True, text=True, check=False)' \
        '    assert result.returncode == 0, f"gpg inspection failed for {path}: {result.stderr}"' \
        '    primaries, all_fingerprints, record_kind = set(), set(), None' \
        '    for line in result.stdout.splitlines():' \
        '        parts = line.split(":")' \
        '        if parts[0] in ("pub", "sub"):' \
        '            record_kind = parts[0]' \
        '        elif parts[0] == "fpr" and len(parts) > 9 and parts[9]:' \
        '            fingerprint = parts[9].upper()' \
        '            all_fingerprints.add(fingerprint)' \
        '            if record_kind == "pub":' \
        '                primaries.add(fingerprint)' \
        '            record_kind = None' \
        '    return primaries, all_fingerprints, result.stdout.lower()' \
        'def parse_stanzas(text):' \
        '    stanzas = []' \
        '    for block in re.split(r"\n\s*\n", text.strip()):' \
        '        lines = [line.strip() for line in block.splitlines() if line.strip() and not line.strip().startswith("#")]' \
        '        if not lines:' \
        '            continue' \
        '        fields = {}' \
        '        for line in lines:' \
        '            assert ":" in line, f"malformed DEB822 line: {line}"' \
        '            field_name, field_value = line.split(":", 1)' \
        '            key = field_name.strip().lower()' \
        '            assert key not in fields, f"duplicate DEB822 field {key}"' \
        '            fields[key] = field_value.strip()' \
        '        stanzas.append(fields)' \
        '    return stanzas' \
        'def check_no_global_google_keys(scoped_all):' \
        '    trusted = [apt_root / "trusted.gpg"]' \
        '    trusted_dir = apt_root / "trusted.gpg.d"' \
        '    if trusted_dir.is_dir():' \
        '        trusted.extend(sorted(trusted_dir.iterdir()))' \
        '    for root in trusted:' \
        '        if not root.is_file():' \
        '            continue' \
        '        _, fingerprints, raw = inspect_keys(root)' \
        '        assert not (fingerprints & scoped_all) and expected_fpr not in fingerprints and "google" not in raw, f"system-wide Google key in {root}"' \
        'def check_no_google_sources(skip=None):' \
        '    sources = [apt_root / "sources.list"]' \
        '    sources_dir = apt_root / "sources.list.d"' \
        '    if sources_dir.is_dir():' \
        '        sources.extend(sorted(sources_dir.iterdir()))' \
        '    for source_file in sources:' \
        '        if source_file == skip:' \
        '            continue' \
        '        if source_file.parent == sources_dir and source_file.name.startswith("google-chrome"):' \
        '            raise AssertionError(f"leftover Google apt source file: {source_file}")' \
        '        if not source_file.is_file():' \
        '            continue' \
        '        text = source_file.read_text(encoding="utf-8", errors="strict")' \
        '        for line in text.splitlines():' \
        '            clean = line.split("#", 1)[0].strip()' \
        '            assert "dl.google.com" not in clean.lower(), f"unexpected Google apt entry in {source_file}: {clean}"' \
        'expected_source = apt_root / "sources.list.d/google-chrome.sources"' \
        'if mode == "--pre-apt":' \
        '    assert keyring.is_file(), "missing scoped google-chrome keyring"' \
        '    scoped_primaries, scoped_all, _ = inspect_keys(keyring)' \
        '    assert scoped_primaries == {expected_fpr}, f"scoped keyring primaries {sorted(scoped_primaries)} != [{expected_fpr}]"' \
        '    fprs_cache.write_text("\n".join(sorted(scoped_all)) + "\n", encoding="utf-8")' \
        '    assert expected_source.is_file(), "missing google-chrome.sources"' \
        '    expected_stanza = {"types": "deb", "uris": "https://dl.google.com/linux/chrome/deb/", "suites": "stable", "components": "main", "architectures": "amd64", "signed-by": str(keyring)}' \
        '    stanzas = parse_stanzas(expected_source.read_text(encoding="utf-8", errors="strict"))' \
        '    assert len(stanzas) == 1, f"expected single stanza in {expected_source}, found {len(stanzas)}"' \
        '    stanza = dict(stanzas[0])' \
        '    enabled = stanza.pop("enabled", "yes").lower()' \
        '    assert enabled == "yes" and stanza == expected_stanza, f"unexpected google-chrome.sources stanza: {stanzas[0]}"' \
        '    check_no_global_google_keys(scoped_all)' \
        '    check_no_google_sources(skip=expected_source)' \
        'elif mode == "--post-apt":' \
        '    assert fprs_cache.is_file(), "missing pre-apt Google fingerprint cache"' \
        '    scoped_all = {line.strip().upper() for line in fprs_cache.read_text(encoding="utf-8").splitlines() if line.strip()}' \
        '    assert expected_fpr in scoped_all, "pre-apt fingerprint cache lacks expected primary key"' \
        '    assert not keyring.exists() and not keyring.is_symlink(), f"leftover build-time Google keyring: {keyring}"' \
        '    check_no_global_google_keys(scoped_all)' \
        '    check_no_google_sources()' \
        'else:' \
        '    raise SystemExit(f"unsupported audit mode: {mode}")' \
        > "${tmpdir}/audit_chrome_apt.py" \
    && python3 "${tmpdir}/audit_chrome_apt.py" --pre-apt "${GOOGLE_CHROME_KEY_FPR}" \
    && apt-get update \
    && apt-get install -y --no-install-recommends google-chrome-stable \
    && rm -rf /var/lib/apt/lists/* \
    && rm -f /etc/cron.daily/google-chrome \
        /etc/apt/sources.list.d/google-chrome* \
        /etc/apt/trusted.gpg.d/google-chrome* \
        /etc/apt/keyrings/google-chrome.gpg \
    && test ! -e /etc/cron.daily/google-chrome \
    && python3 "${tmpdir}/audit_chrome_apt.py" --post-apt "${GOOGLE_CHROME_KEY_FPR}" \
    && printf '{\n  "MetricsReportingEnabled": false,\n  "UserFeedbackAllowed": false,\n  "ComponentUpdatesEnabled": false,\n  "BackgroundModeEnabled": false,\n  "NetworkPredictionOptions": 2,\n  "SyncDisabled": true,\n  "SpellcheckEnabled": false,\n  "UrlKeyedAnonymizedDataCollectionEnabled": false\n}\n' \
        > /etc/opt/chrome/policies/managed/kamerton-no-telemetry.json \
    && chmod 0644 /etc/opt/chrome/policies/managed/kamerton-no-telemetry.json

# 3. Pinned uv release tarball verified against its published SHA-256 digest, providing
#    the pinned Python release via UV_PYTHON_INSTALL_DIR.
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

# 4. Pinned Node.js (with npm) verified against the Containerfile-pinned SHA-256 digest.
RUN set -eu \
    && tmpdir="$(mktemp -d)" \
    && trap 'rm -rf "$tmpdir"' EXIT \
    && tarball="node-v${NODE_VERSION}-linux-x64.tar.xz" \
    && curl -fsSL "https://nodejs.org/dist/v${NODE_VERSION}/${tarball}" -o "${tmpdir}/${tarball}" \
    && printf '%s  %s\n' "${NODE_SHA256}" "${tmpdir}/${tarball}" > "${tmpdir}/node.sha256" \
    && sha256sum --check "${tmpdir}/node.sha256" \
    && tar -xJf "${tmpdir}/${tarball}" -C /usr/local --strip-components=1

# 5. Pinned .NET SDK tarball verified against Microsoft's published SHA-512 digest.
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

# 6. Pinned rustup-init archive verified against its published SHA-256 digest, installing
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

# 7. Pinned Julia tarball verified against the Containerfile-pinned SHA-256 digest.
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

# 8. Hash-locked Modular MAX, Mojo, and mblack installed into a dedicated venv (--require-hashes).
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

# 9. Fail-closed in-image verification of installed toolchain versions, MAX package versions,
#    Rust inventory, Chrome managed policy JSON, and google-chrome --version (no headless
#    Chrome launch during networked build; floor check and headless smoke run in --network=none).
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
    && browser_ver="$(google-chrome --version)" \
    && test -n "$browser_ver" \
    && python3 -c 'import json; p = json.loads(open("/etc/opt/chrome/policies/managed/kamerton-no-telemetry.json").read()); assert isinstance(p, dict) and p.get("MetricsReportingEnabled") is False and p.get("UserFeedbackAllowed") is False and p.get("BackgroundModeEnabled") is False and p.get("ComponentUpdatesEnabled") is False and p.get("SyncDisabled") is True and p.get("SpellcheckEnabled") is False and p.get("UrlKeyedAnonymizedDataCollectionEnabled") is False and type(p.get("NetworkPredictionOptions")) is int and p.get("NetworkPredictionOptions") == 2' \
    && npm --version >/dev/null \
    && gcc --version >/dev/null \
    && java -version >/dev/null 2>&1 \
    && make --version >/dev/null \
    && git --version >/dev/null

WORKDIR /workspace
