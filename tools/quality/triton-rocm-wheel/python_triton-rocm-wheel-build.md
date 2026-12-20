python_triton ROCm 10.2.0 meta-wheel recipe: CPython 3.14.10 with its pip 26.3 frontend

AMD distributes rocm 10.2.0 as a source archive that inspects the machine it is built on. Its
source hash does not belong in the binary-only runtime lock. Build the pure wheel offline, twice,
with the fixed builder-only target-family input below. That input is not a runtime or engine
override. Torch requests rocm[libraries], not a device package.

Authenticate these input archives before building:
- rocm-10.2.0.tar.gz, 29416 bytes,
  SHA-256 1ed367cf6fcaeb183ac2cb930605320c6486888881b7d523c998f521f328f027
  https://stable.repo.amd.com/rocm/core/whl-next/rocm/rocm-10.2.0.tar.gz
- setuptools-81.0.0-py3-none-any.whl, 1062021 bytes,
  SHA-256 fdd925d5c5d9f62e4b74b30d6dd7828ce236fd6ed998a08d81de62ce5a6310d6
  https://stable.repo.amd.com/rocm/core/whl-next/setuptools/
Supplier metadata is evidence, not authority.

Each build is limited to 600 s and the pair to 1800 s. In a fresh working directory create
separate home-N, tmp-N and out-N for N = 1 and 2, and expose only the authenticated
setuptools 81 wheel in builder-inputs. The frontend is an installed CPython 3.14.10 with pip
26.3, never replaced. PEP 517 may populate only its own fresh build environment. The runtime's
setuptools 84.2.1 from python_triton-rocm-runtime.lock.txt is not changed by this recipe.

Run this invocation for N = 1, then 2, with absolute local paths
($ROCM_PATH is the selected ROCm SDK root):

```sh
env -i PATH=$ROCM_PATH/bin:/usr/bin:/bin LC_ALL=C.UTF-8 TZ=UTC \
  HOME=<work>/home-N TMPDIR=<work>/tmp-N PYTHONNOUSERSITE=1 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 SOURCE_DATE_EPOCH=315532800 \
  ROCM_SDK_TARGET_FAMILY=gfx1151 \
  HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES= \
  PIP_CONFIG_FILE=/dev/null PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
  PIP_NO_INPUT=1 HTTP_PROXY=http://127.0.0.1:9 \
  HTTPS_PROXY=http://127.0.0.1:9 ALL_PROXY=http://127.0.0.1:9 \
  <frontend-python> -I -B -m pip wheel -v --no-deps --no-index \
  --find-links <work>/builder-inputs --no-cache-dir --progress-bar off \
  --config-settings=--build-option=--compression=stored \
  -w <work>/out-N <work>/rocm-10.2.0.tar.gz
```

Start each command in a subshell with `umask 022` so the caller's file mode mask is not an
input to the wheel build. Pass `--config-settings=--build-option=--compression=stored` so every
wheel member is written uncompressed (`ZIP_STORED`) and the archive digest does not depend on the
interpreter's zlib implementation.

Require one rocm-10.2.0-py3-none-any.whl from each independent call, byte-identical, with every
member stored uncompressed (`ZIP_STORED`). The expected archive is 109111 bytes,
SHA-256 070f7d03655dcdff9199bc7961a304f55e5fc7b93622b27c27e2040e5a2be30e.
Validate every wheel RECORD hash and size against its actual member, and compare the complete
11-file source census with the authenticated source archive. Record the generic device extra
rocm-sdk-device-gfx1151==10.2.0 explicitly. A clean-machine bootstrap authenticates this
expected archive identity; it does not require ROCm to be installed already.

To compare with an existing installation, compare all 15 common hashed wheel members against
the installed RECORD and the actual installed bytes, including METADATA, WHEEL,
entry_points, top_level and all 11 Python source files. Installation-only rows (INSTALLER,
REQUESTED, the generated console script, pyc files and RECORD) are classified separately;
verify every hashed installed row. Any reproducibility or common-member mismatch stops the
build; never accept from metadata alone or edit generated metadata by hand. Keep failures and
their output.

This recipe produces a binary archive input. It is not an installed upgrade, a GPU,
numerical or contraction qualification, or a benchmark result.
