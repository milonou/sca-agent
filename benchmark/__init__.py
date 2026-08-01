"""Open, reproducible benchmark harness for the SCA agent.

Modules:
- sca_common      : AES S-box / Hamming-weight tables + universal-schema H5 writer + manifest helpers
- generate_synthetic : create leaky vs first-order-masked synthetic datasets
- convert_ascad / convert_dpav4 : map public datasets into the universal H5 schema
- run_benchmark   : run the agent (ablation configs) and a tool-only baseline over N runs
- verifier        : check the agent verdict against the deterministic tool metric (hallucination rate)
- score           : aggregate runs.csv into accuracy / FPR-FNR / hallucination / ML-vs-stat / efficiency tables
"""
