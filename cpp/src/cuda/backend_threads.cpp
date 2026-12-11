// The passes of the device on the threads of a pool. Nodes of one level do
// not depend on each other, nor do the counts of two edge types, so the
// level and the types are split into blocks. A sum is taken over the same
// terms in the same order whatever the number of threads: results do not
// depend on it.
//
// Unlike the kernels (and backend_reference.cpp, which mirrors them), a sum
// of probabilities is not built up pair by pair: the largest term is taken
// out and the rest summed as plain numbers, one exp per term and one log
// per sum. The results agree to rounding. A count below the smallest
// double is zero here.
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "ccgi/cuda/backend.hpp"

namespace ccgi::cuda {

namespace {

constexpr double kZero = -std::numeric_limits<double>::infinity();
constexpr std::size_t z(int i) noexcept { return static_cast<std::size_t>(i); }

// Blocks smaller than this are not worth handing to another thread.
constexpr int kBlock = 1024;

// Edges whose counts are summed on one thread; fixed, so that the sums do
// not depend on the number of threads.
constexpr int kCountBlock = 1 << 16;

// log of the sum of the probabilities whose logs are term(0..n) and start.
// The terms are computed once, into `terms`.
template <typename Term>
double log_sum(int n, double start, std::vector<double>& terms, Term&& term) {
  terms.resize(z(n));
  double largest = start;
  for (int i = 0; i < n; ++i) {
    const double value = term(i);
    terms[z(i)] = value;
    largest = value > largest ? value : largest;
  }
  if (largest == kZero) {
    // Nothing, or something that is not a number.
    for (int i = 0; i < n; ++i) {
      if (std::isnan(terms[z(i)])) {
        return terms[z(i)];
      }
    }
    return std::isnan(start) ? start : kZero;
  }
  double sum = std::exp(start - largest);
  for (int i = 0; i < n; ++i) {
    sum += std::exp(terms[z(i)] - largest);  // exp of -infinity is 0, and NaN stays
  }
  return largest + std::log(sum);
}

class ThreadedBatch final : public DeviceBatch {
 public:
  ThreadedBatch(const ForestTopology& topology, util::ThreadPool& pool)
      : t_(topology), pool_(&pool), scratch_(z(pool.size())) {
    // The weight of an edge is looked up by its type: the table of the
    // types is small, an array by edge is not.
    in_type_.resize(z(t_.in_edges));
    for (int k = 0; k < t_.in_edges; ++k) {
      in_type_[z(k)] = t_.edge_type[z(t_.in_edge_id[z(k)])];
    }
    alpha_.resize(z(t_.nodes));
    beta_.resize(z(t_.internal_nodes));
    count_blocks_ = (t_.edges + kCountBlock - 1) / kCountBlock;
    block_counts_.resize(z(count_blocks_) * z(t_.edge_types));
  }

  void run(std::span<const double> type_weights, std::span<double> sentence_ll, std::span<double> type_log_counts,
           std::array<double, 3>& timing_ms) override {
    if (type_weights.size() < z(t_.edge_types) || type_log_counts.size() < z(t_.edge_types) ||
        sentence_ll.size() < z(t_.sentences)) {
      throw std::invalid_argument("Buffers smaller than the forest batch");
    }
    timing_ms = {0, 0, 0};
    const double* weight = type_weights.data();
    std::fill(alpha_.begin(), alpha_.begin() + t_.internal_nodes, kZero);
    std::fill(alpha_.begin() + t_.internal_nodes, alpha_.end(), 0.0);  // the words are observed
    std::fill(beta_.begin(), beta_.end(), kZero);
    const auto alpha_of = [&](int node) { return node >= 0 ? alpha_[z(node)] : 0.0; };

    // Inside, from the words up.
    for (int level = 1; level <= t_.max_bottom_level; ++level) {
      blocks(t_.bottom_level_start[z(level)], t_.bottom_level_end[z(level)], [&](int begin, int end, int worker) {
        std::vector<double>& terms = scratch_[z(worker)];
        for (int u = begin; u < end; ++u) {
          const int first = t_.out_edge_offset[z(u)];
          alpha_[z(u)] = log_sum(t_.out_edge_offset[z(u) + 1] - first, kZero, terms, [&](int i) {
            const std::size_t e = z(first + i);
            return weight[t_.edge_type[e]] + alpha_[z(t_.edge_left[e])] + alpha_of(t_.edge_right[e]);
          });
        }
      });
    }
    for (int s = 0; s < t_.sentences; ++s) {
      const int root = t_.sent_root_node[z(s)];
      sentence_ll[z(s)] = root >= 0 ? alpha_[z(root)] : kZero;
      if (root >= 0) {
        beta_[z(root)] = 0.0;
      }
    }

    // Outside, from the roots down.
    for (int depth = 1; depth <= t_.max_top_level; ++depth) {
      blocks(t_.top_level_start[z(depth)], t_.top_level_end[z(depth)], [&](int begin, int end, int worker) {
        std::vector<double>& terms = scratch_[z(worker)];
        for (int i = begin; i < end; ++i) {
          const int u = t_.top_order_nodes[z(i)];
          const int first = t_.in_edge_offset[z(u)];
          beta_[z(u)] = log_sum(t_.in_edge_offset[z(u) + 1] - first, beta_[z(u)], terms, [&](int j) {
            const std::size_t k = z(first + j);
            return beta_[z(t_.in_parent[k])] + weight[in_type_[k]] + alpha_of(t_.in_sibling[k]);
          });
        }
      });
    }

    // Expected counts by edge type. The share of an edge in its sentence is
    // a probability, so these are summed as plain numbers: within a block of
    // edges, then over the blocks.
    const std::size_t types = z(t_.edge_types);
    pool_->run(z(count_blocks_), [&](std::size_t block, int /*worker*/) {
      double* counts = block_counts_.data() + block * types;
      std::fill(counts, counts + types, 0.0);
      const int end = std::min(t_.edges, (static_cast<int>(block) + 1) * kCountBlock);
      for (int i = static_cast<int>(block) * kCountBlock; i < end; ++i) {
        const std::size_t e = z(i);
        const double ll = sentence_ll[z(t_.edge_sent[e])];
        if (ll == kZero) {
          continue;
        }
        const int type = t_.edge_type[e];
        counts[type] += std::exp(beta_[z(t_.edge_parent[e])] + weight[type] + alpha_[z(t_.edge_left[e])] +
                                 alpha_of(t_.edge_right[e]) - ll);
      }
    });
    for (std::size_t type = 0; type < types; ++type) {
      double sum = 0.0;
      for (std::size_t block = 0; block < z(count_blocks_); ++block) {
        sum += block_counts_[block * types + type];
      }
      type_log_counts[type] = std::log(sum);
    }
  }

 private:
  // work(begin, end, worker) over [begin, end) in blocks, on the pool when
  // there is more than one.
  template <typename Work>
  void blocks(int begin, int end, Work&& work) {
    const int count = end - begin;
    if (count <= 0) {
      return;
    }
    if (pool_->size() == 1 || count < 2 * kBlock) {
      work(begin, end, 0);
      return;
    }
    const int size = std::max(kBlock, (count + pool_->size() * 4 - 1) / (pool_->size() * 4));
    pool_->run(z((count + size - 1) / size), [&](std::size_t index, int worker) {
      const int from = begin + static_cast<int>(index) * size;
      work(from, std::min(end, from + size), worker);
    });
  }

  ForestTopology t_;
  util::ThreadPool* pool_;
  std::vector<std::vector<double>> scratch_;  // by worker: the terms of a sum
  std::vector<int> in_type_;                  // by in-edge: the type of the edge
  std::vector<double> alpha_;
  std::vector<double> beta_;
  int count_blocks_ = 0;
  std::vector<double> block_counts_;  // by block of edges, by type
};

class ThreadedBackend final : public Backend {
 public:
  explicit ThreadedBackend(util::ThreadPool& pool) : pool_(&pool) {}
  [[nodiscard]] std::string description() const override {
    return "CPU, " + std::to_string(pool_->size()) + " thread(s)";
  }
  [[nodiscard]] long long free_memory() const override { return -1; }
  [[nodiscard]] std::unique_ptr<DeviceBatch> upload(const ForestTopology& topology) override {
    return std::make_unique<ThreadedBatch>(topology, *pool_);
  }

 private:
  util::ThreadPool* pool_;
};

}  // namespace

std::unique_ptr<Backend> threaded_backend(util::ThreadPool& pool) { return std::make_unique<ThreadedBackend>(pool); }

}  // namespace ccgi::cuda
