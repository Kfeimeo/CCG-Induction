#pragma once

// A fixed set of worker threads for loops over independent items
// (the executors of CCGInduction.parser.Mapper and its users).

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace ccgi::util {

class ThreadPool {
 public:
  /// A pool of `threads` threads including the caller's; at least one.
  explicit ThreadPool(int threads);
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  [[nodiscard]] int size() const noexcept { return static_cast<int>(workers_.size()) + 1; }

  /// Calls task(index, worker) for every index below count and returns when
  /// all calls have ended. `worker` is below size() and no two calls with
  /// the same worker overlap. Indices are handed out in ascending order.
  /// The first exception a call throws is thrown here; the remaining
  /// indices are then skipped. Not reentrant.
  void run(std::size_t count, const std::function<void(std::size_t index, int worker)>& task);

 private:
  void work(int worker);
  void drain(int worker);

  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::condition_variable wake_;
  std::condition_variable done_;
  const std::function<void(std::size_t, int)>* task_ = nullptr;
  std::size_t next_ = 0;
  std::size_t count_ = 0;
  std::size_t generation_ = 0;
  int busy_ = 0;
  bool stop_ = false;
  std::exception_ptr error_;
};

/// Maps consecutive blocks of `block` items on the pool and hands the
/// results to `consume` in the order of the blocks, on the calling thread.
/// What is computed and the order it is consumed in do not depend on the
/// number of threads. compute(begin, end, worker) returns the result of a block.
template <typename Compute, typename Consume>
void ordered_blocks(ThreadPool& pool, std::size_t items, std::size_t block, Compute&& compute, Consume&& consume) {
  using Result = decltype(compute(std::size_t{0}, std::size_t{0}, 0));
  const std::size_t blocks = (items + block - 1) / block;
  const std::size_t round = static_cast<std::size_t>(pool.size()) * 4;
  std::vector<Result> results;
  for (std::size_t first = 0; first < blocks; first += round) {
    const std::size_t n = std::min(round, blocks - first);
    results.clear();
    results.resize(n);
    pool.run(n, [&](std::size_t index, int worker) {
      const std::size_t begin = (first + index) * block;
      results[index] = compute(begin, std::min(items, begin + block), worker);
    });
    for (Result& result : results) {
      consume(std::move(result));
    }
  }
}

}  // namespace ccgi::util
