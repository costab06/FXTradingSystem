# Financial platform consolidation

FX first, multi-asset by design. Selectively migrate useful capabilities; do not preserve redundant implementations.

| Source | Disposition | Remaining work |
|---|---|---|
| FXMarket | Retire after migration | Live execution and reconciliation |
| FXAgents | Retire after migration | Remaining analysts and orchestration |
| forex_stat_arb | Retire after migration | Verify dependency removal and archive |
| regime_detection | Retire after migration | Native HMM validation, filtering, persistence, bindings and features |
| OpenAgentFabric | Retain | Independent orchestration |
| nnsd and nnsd_client | Retain | Independent neural compute |

Native HMM source selected from regime_detection.zip: model and CUDA implementation, shared utilities. Excluded standalone application, data ingestion, reporting, generated binaries, build trees and experimental outputs. Feature engineering may be adapted later. CPU static library and inference smoke test built successfully with Eigen source from the original archive. CUDA remains unverified.

Build from repository root:

```sh
cmake -S native/hmm -B build/hmm -DCMAKE_BUILD_TYPE=Release
cmake --build build/hmm -j2
ctest --test-dir build/hmm --output-on-failure
```

Eigen 3.4 is located locally or fetched by CMake. Enable CUDA explicitly with `-DHMM_CUDA=ON` and configure CUDA architectures for the target GPU. Do not delete source repositories until useful functionality is validated, dependencies removed and recoverable archives verified.
