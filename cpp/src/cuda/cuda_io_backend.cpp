// The GPU behind cuda_io.h. Only part of builds with CCGI_ENABLE_CUDA.
#include <stdexcept>

#include "ccgi/cuda/backend.hpp"
#include "cuda_io.h"

namespace ccgi::cuda::detail {

namespace {

class CudaBatch final : public DeviceBatch {
 public:
  explicit CudaBatch(const ForestTopology& t) : sentences_(t.sentences), edge_types_(t.edge_types) {
    std::string error;
    context_ = cudaIoCreateBatch(
        t.sentences, t.nodes, t.internal_nodes, t.edges, t.in_edges, t.max_bottom_level, t.max_top_level,
        t.edge_types, t.sent_root_node.data(), t.bottom_level_start.data(), t.bottom_level_end.data(),
        t.out_edge_offset.data(), t.edge_parent.data(), t.edge_left.data(), t.edge_right.data(), t.edge_sent.data(),
        t.edge_type.data(), t.top_level_start.data(), t.top_level_end.data(), t.top_order_nodes.data(),
        t.in_edge_offset.data(), t.in_parent.data(), t.in_sibling.data(), t.in_edge_id.data(), error);
    if (context_ == nullptr) {
      throw std::runtime_error("CUDA: " + error);
    }
  }
  ~CudaBatch() override { cudaIoDestroyBatch(context_); }
  CudaBatch(const CudaBatch&) = delete;
  CudaBatch& operator=(const CudaBatch&) = delete;

  void run(std::span<const double> type_weights, std::span<double> sentence_ll, std::span<double> type_log_counts,
           std::array<double, 3>& timing_ms) override {
    if (type_weights.size() < static_cast<std::size_t>(edge_types_) ||
        type_log_counts.size() < static_cast<std::size_t>(edge_types_) ||
        sentence_ll.size() < static_cast<std::size_t>(sentences_)) {
      throw std::invalid_argument("Buffers smaller than the forest batch");
    }
    std::string error;
    if (!cudaIoRunTypeIteration(context_, type_weights.data(), sentence_ll.data(), type_log_counts.data(),
                                timing_ms.data(), error)) {
      throw std::runtime_error("CUDA: " + error);
    }
  }

 private:
  CudaBatchContext* context_ = nullptr;
  int sentences_;
  int edge_types_;
};

class CudaBackend final : public Backend {
 public:
  CudaBackend() {
    std::string error;
    description_ = cudaIoGetDeviceInfo(error);
    if (description_.empty()) {
      throw std::runtime_error("CUDA: " + error);
    }
  }
  [[nodiscard]] std::string description() const override { return description_; }
  [[nodiscard]] long long free_memory() const override {
    std::string error;
    const long long bytes = cudaIoGetFreeMemoryBytes(error);
    if (bytes < 0) {
      throw std::runtime_error("CUDA: " + error);
    }
    return bytes;
  }
  [[nodiscard]] std::unique_ptr<DeviceBatch> upload(const ForestTopology& topology) override {
    return std::make_unique<CudaBatch>(topology);
  }

 private:
  std::string description_;
};

}  // namespace

Backend& cuda_io_backend() {
  static CudaBackend backend;  // throws, and is tried again, while there is no device
  return backend;
}

}  // namespace ccgi::cuda::detail
