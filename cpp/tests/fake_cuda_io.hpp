#pragma once
// Knobs of the CPU stand-in for the cuda_io.h interface.
namespace ccgi::test {

/// What the stand-in reports as free device memory.
extern long long fake_cuda_free_bytes;
/// Batches created and not destroyed, and created in all.
extern int fake_cuda_live_batches;
extern int fake_cuda_created_batches;

}  // namespace ccgi::test
