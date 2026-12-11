// The kernels of cuda_io.cu as loops: the same passes over the same arrays
// in the same arithmetic. Checks the encoding of the forests without a GPU.
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "ccgi/cuda/backend.hpp"

namespace ccgi::cuda {

namespace {

constexpr double kZero = -std::numeric_limits<double>::infinity();
constexpr double kLogBig = 40.0;
constexpr std::size_t z(int i) noexcept { return static_cast<std::size_t>(i); }

double log_add(double a, double b) {
  if (std::isnan(a) || std::isnan(b)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  if (a == kZero) {
    return b;
  }
  if (b == kZero) {
    return a;
  }
  const double larger = a > b ? a : b;
  const double smaller = a > b ? b : a;
  if (larger - smaller > kLogBig) {
    return larger;
  }
  return larger + std::log1p(std::exp(smaller - larger));
}

class ReferenceBatch final : public DeviceBatch {
 public:
  explicit ReferenceBatch(const ForestTopology& topology) : t_(topology) {}

  void run(std::span<const double> type_weights, std::span<double> sentence_ll, std::span<double> type_log_counts,
           std::array<double, 3>& timing_ms) override {
    if (type_weights.size() < z(t_.edge_types) || type_log_counts.size() < z(t_.edge_types) ||
        sentence_ll.size() < z(t_.sentences)) {
      throw std::invalid_argument("Buffers smaller than the forest batch");
    }
    timing_ms = {0, 0, 0};
    std::vector<double> weight(z(t_.edges));
    for (int e = 0; e < t_.edges; ++e) {
      weight[z(e)] = type_weights[z(t_.edge_type[z(e)])];
    }
    std::vector<double> alpha(z(t_.nodes), 0.0);  // the words are observed
    std::vector<double> beta(z(t_.internal_nodes), kZero);
    for (int u = 0; u < t_.internal_nodes; ++u) {
      alpha[z(u)] = kZero;
    }
    const auto alpha_of = [&](int node) { return node >= 0 ? alpha[z(node)] : 0.0; };

    // Inside, from the words up.
    for (int level = 1; level <= t_.max_bottom_level; ++level) {
      for (int u = t_.bottom_level_start[z(level)]; u < t_.bottom_level_end[z(level)]; ++u) {
        double sum = kZero;
        for (int e = t_.out_edge_offset[z(u)]; e < t_.out_edge_offset[z(u) + 1]; ++e) {
          sum = log_add(sum, weight[z(e)] + alpha[z(t_.edge_left[z(e)])] + alpha_of(t_.edge_right[z(e)]));
        }
        alpha[z(u)] = sum;
      }
    }
    for (int s = 0; s < t_.sentences; ++s) {
      const int root = t_.sent_root_node[z(s)];
      sentence_ll[z(s)] = root >= 0 ? alpha[z(root)] : kZero;
      if (root >= 0) {
        beta[z(root)] = 0.0;
      }
    }

    // Outside, from the roots down.
    for (int depth = 1; depth <= t_.max_top_level; ++depth) {
      for (int i = t_.top_level_start[z(depth)]; i < t_.top_level_end[z(depth)]; ++i) {
        const int u = t_.top_order_nodes[z(i)];
        double sum = beta[z(u)];
        for (int k = t_.in_edge_offset[z(u)]; k < t_.in_edge_offset[z(u) + 1]; ++k) {
          sum = log_add(sum, beta[z(t_.in_parent[z(k)])] + weight[z(t_.in_edge_id[z(k)])] +
                                 alpha_of(t_.in_sibling[z(k)]));
        }
        beta[z(u)] = sum;
      }
    }

    // Expected counts by edge type.
    for (int type = 0; type < t_.edge_types; ++type) {
      type_log_counts[z(type)] = kZero;
    }
    for (int e = 0; e < t_.edges; ++e) {
      const double ll = sentence_ll[z(t_.edge_sent[z(e)])];
      const double term = beta[z(t_.edge_parent[z(e)])] + weight[z(e)] + alpha[z(t_.edge_left[z(e)])] +
                          alpha_of(t_.edge_right[z(e)]);
      if (term == kZero || ll == kZero) {
        continue;
      }
      double& count = type_log_counts[z(t_.edge_type[z(e)])];
      count = log_add(count, term - ll);
    }
  }

 private:
  ForestTopology t_;
};

class ReferenceBackend final : public Backend {
 public:
  [[nodiscard]] std::string description() const override { return "CPU reference kernels"; }
  [[nodiscard]] long long free_memory() const override { return -1; }
  [[nodiscard]] std::unique_ptr<DeviceBatch> upload(const ForestTopology& topology) override {
    return std::make_unique<ReferenceBatch>(topology);
  }
};

}  // namespace

Backend& reference_backend() {
  static ReferenceBackend backend;
  return backend;
}

bool cuda_compiled() noexcept {
#ifdef CCGI_HAVE_CUDA
  return true;
#else
  return false;
#endif
}

Backend& cuda_backend() {
#ifdef CCGI_HAVE_CUDA
  return detail::cuda_io_backend();
#else
  throw std::runtime_error(
      "ioBackend=cuda, but this build has no CUDA support: configure with -DCCGI_ENABLE_CUDA=ON, "
      "or use ioBackend=cpu");
#endif
}

}  // namespace ccgi::cuda
