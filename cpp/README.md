# C++20 port

Work-in-progress port of the Java CCG induction code. The Java sources under
`src/` remain the reference implementation.

## Build and test

Needs CMake 3.24+, Ninja, a C++20 compiler (GCC 13 and Clang 18 are tested)
and zlib. GoogleTest is taken from the system or fetched during configuration.

```sh
cd cpp
cmake --preset release
cmake --build --preset release
ctest --preset release
```

Presets: `release`, `debug`, `asan` (AddressSanitizer + UBSan) and `tsan`
(ThreadSanitizer). All of them treat warnings as errors.

Floating point follows the `strictfp` Java code: no fast-math and no FMA
contraction (`-ffp-contract=off`).

## Validation

Results are compared with the Java reference data in `../golden`; see
`../golden/README.md` for the format and the equivalence standard.
