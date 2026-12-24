# Reproducing the Connector V2 CPU checks

Run from this checkout on Linux with a C++17 compiler, Python development headers and CMake. The verified environment used AArch64, Python 3.12.13, vLLM 0.34.0, PyTorch 2.13.0 CPU, Transformers 5.19.0, NumPy 2.3.5, wrapt 1.17.2 and pytest 9.2.0. Use an isolated environment with no accelerator devices. The native tests pass host memory to the simulator. **Never enable these tests with a hardware DMA build.**

## Build a matching native runtime

Use a clean work directory outside the repository. The offline build assumes compatible fmt, spdlog, zlib and pybind11 sources in the four corresponding vendor directories of the temporary source copy. The standard CMake dependency resolution can populate those directories instead where network access is available. The source archive contains tracked files at HEAD.

```bash
set -eo pipefail
work=$(mktemp -d)
mkdir -p "$work/source" "$work/tmp"
git archive HEAD | tar -x -C "$work/source"
cd "$work/source"
export TMPDIR="$work/tmp"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_TARGET_DEVICE=cpu VLLM_PLUGINS="" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
if [ -n "${VENDOR_SOURCES:-}" ]; then
    for name in fmt spdlog zlib pybind11; do
        cp -a "$VENDOR_SOURCES/$name" ucm/shared/vendor/
    done
    download=OFF
else
    download=ON
fi
cmake -S . -B "$work/build" \
  -DUCM_MAJOR_VERSION=2 -DRUNTIME_ENVIRONMENT=simu \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_UNIT_TESTS=OFF \
  -DDOWNLOAD_DEPENDENCE="$download" -DCMAKE_INSTALL_PREFIX="$work/runtime" \
  -DPYTHON_EXECUTABLE="$(command -v python3)" \
  -DPython_EXECUTABLE="$(command -v python3)" \
  -DPython_INCLUDE_DIR="$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')" \
  -DPython_ROOT_DIR="$(python3 -c 'import sys; print(sys.prefix)')"
cmake --build "$work/build" --parallel 4
cmake --install "$work/build" --config Release --component ucm
ln -s "$work/runtime/ucm/_libs" ucm/_libs
for f in "$work"/runtime/ucm/shared/{infra,metrics}/*.so; do
    ln -s "$f" "ucm/shared/$(basename "$(dirname "$f")")/"
done
export PYTHONPATH="$work/source:$work/runtime:${PYTHONPATH:-}"
python3 -c 'from ucm._libs import ucm_proxy; print(ucm_proxy.__file__)'
```

The proxy must resolve inside the temporary tree. The links only expose the native build to the matching Python source. No installed vLLM or UCM files are replaced.

## Early POSIX support

The lease helper is required for early Cache and Posix. Enabling observation in the pipeline is optional. From the temporary source directory above, compile the extension against the same V2 headers and fmt version used by the proxy. The plugin is separate from the upstream CMake targets. For deployment, install the matching shared library next to the proxy on every process. Never copy a simulator runtime into a hardware deployment.

```bash
g++ -std=c++17 -O2 -Wall -Wextra -Werror -fPIC -fvisibility=hidden -shared \
  -fstack-protector-strong -D_FORTIFY_SOURCE=2 -DFMT_HEADER_ONLY \
  -Iucm/common -Iucm/v2/store -Iucm/shared/vendor/fmt/include \
  ucm/integration/vllm/v2/early_observer.cc -Wl,-z,defs,-z,relro,-z,now \
  -o "$work/runtime/ucm/_libs/libucm_store_lookupobserver.so"
export UCM_V2_OBSERVER_TEST=1
```

## Validate

```bash
export UCM_V2_SIMU_TEST=1
python3 -B -m pytest -q --confcutdir=test/suites/Unit/connector/v2 \
  -p no:cacheprovider --override-ini="addopts=" --tb=short \
  --junitxml="$work/v2.xml" test/suites/Unit/connector/v2
```

- `test_early_prefetch.py` checks HRRN ordering, partial grants, callbacks, cancellation and multi-rank completion.
- `test_early_mixed.py` checks full-prefill fit, window ownership, unsuccessful admission, missing ranges and the first-layer gate.
- `test_early_native.py` builds a local two-layer model configuration without weights. It creates a real V2 Cache and POSIX store, dumps and offloads two blocks, opens a fresh cache domain, then uses the real vLLM scheduler, native worker and CPU KV tensors. The passing path checks all 16,384 restored bytes. Additional cases check a full step, the 50% boundary, insufficient budget, and an early-only step with no scheduled tokens.
- The same native fixture covers synchronous bulk loading, the default early switch, both demand modes with prefetch explicitly off and the stock scheduler selection.
- `test_early_worker.py` checks layer advancement, missing callbacks, failure protection, teardown and the example YAML. `test_early_observer.py` checks scoring, shared read leases and mixed-hit protection with the native plugin. The single-slot retry case in `test_early_native.py` also verifies the transferred bytes.
- The rest of the directory covers upstream connector behavior, layouts, transfer planning and receipts. Verify the test summary has no skips when both opt-ins are set. The example YAML is resolved relative to the test checkout.

The functional test does not run model inference or measure performance. Before deployment, verify the target platform's attention callbacks, rank topology, cancellation during real DMA, outputs, TTFT and throughput under a controlled workload. See [README.md](README.md) for enablement and limits.
