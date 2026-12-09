#pragma once
// Where the inside-outside over a forest batch runs
// (CCGInduction.learning.cuda.CudaNativeBridge).
#include <array>
#include <memory>
#include <span>
#include <string>

#include "ccgi/cuda/forest_batch.hpp"
#include "ccgi/util/thread_pool.hpp"

namespace ccgi::cuda {

/// A forest batch held by a device.
class DeviceBatch {
 public:
  virtual ~DeviceBatch() = default;
  /// One pass of inside-outside. Takes a log weight per edge type; gives the
  /// log likelihood of every sentence (log 0 without a parse) and the log
  /// of the expected count of every edge type. timing_ms: copying to the
  /// device, computing, copying back.
  virtual void run(std::span<const double> type_weights, std::span<double> sentence_ll,
                   std::span<double> type_log_counts, std::array<double, 3>& timing_ms) = 0;
};

class Backend {
 public:
  virtual ~Backend() = default;
  [[nodiscard]] virtual std::string description() const = 0;
  /// Free device memory in bytes; negative when there is no limit to mind.
  [[nodiscard]] virtual long long free_memory() const = 0;
  [[nodiscard]] virtual std::unique_ptr<DeviceBatch> upload(const ForestTopology& topology) = 0;
};

/// The kernels of the CUDA backend as plain loops on the calling thread.
Backend& reference_backend();

/// The same passes on the threads of `pool`, which must outlive the backend
/// and its batches. Results do not depend on the number of threads and agree
/// with the kernels to rounding.
std::unique_ptr<Backend> threaded_backend(util::ThreadPool& pool);

/// True when the library was built with CCGI_ENABLE_CUDA.
[[nodiscard]] bool cuda_compiled() noexcept;

/// The GPU. Throws std::runtime_error when the library was built without
/// CUDA or no device is available.
Backend& cuda_backend();

namespace detail {
/// The backend on top of cuda_io.h; only in builds with CUDA.
Backend& cuda_io_backend();
}  // namespace detail

}  // namespace ccgi::cuda
