#include <gtest/gtest.h>

#include <atomic>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "ccgi/util/thread_pool.hpp"

namespace {

using ccgi::util::ThreadPool;

TEST(ThreadPool, RunsEveryIndexOnce) {
  for (const int threads : {1, 2, 5}) {
    ThreadPool pool(threads);
    EXPECT_EQ(pool.size(), threads);
    std::vector<std::atomic<int>> calls(1000);
    std::vector<std::atomic<int>> active(static_cast<std::size_t>(threads));
    std::atomic<bool> overlap{false};
    for (int repeat = 0; repeat < 20; ++repeat) {
      pool.run(calls.size(), [&](std::size_t index, int worker) {
        ASSERT_LT(worker, threads);
        if (active[static_cast<std::size_t>(worker)].fetch_add(1) != 0) {
          overlap = true;
        }
        calls[index].fetch_add(1);
        active[static_cast<std::size_t>(worker)].fetch_sub(1);
      });
    }
    for (const auto& count : calls) {
      EXPECT_EQ(count.load(), 20);
    }
    EXPECT_FALSE(overlap.load());
    pool.run(0, [](std::size_t, int) { FAIL(); });
  }
}

TEST(ThreadPool, PassesOnTheFirstException) {
  ThreadPool pool(4);
  std::atomic<int> calls{0};
  EXPECT_THROW(pool.run(10000,
                        [&](std::size_t index, int) {
                          ++calls;
                          if (index == 17) {
                            throw std::runtime_error("seventeen");
                          }
                        }),
               std::runtime_error);
  EXPECT_GE(calls.load(), 1);  // how many of the others still ran is up to the scheduler
  // The pool is usable afterwards.
  std::atomic<int> sum{0};
  pool.run(100, [&](std::size_t index, int) { sum += static_cast<int>(index); });
  EXPECT_EQ(sum.load(), 4950);
}

TEST(ThreadPool, OrderedBlocksDoNotDependOnTheThreads) {
  std::vector<double> values(1003);
  std::iota(values.begin(), values.end(), 0.1);
  std::vector<std::vector<double>> sums;
  for (const int threads : {1, 3, 8}) {
    ThreadPool pool(threads);
    std::vector<double> partial;
    std::size_t expected_begin = 0;
    ccgi::util::ordered_blocks(
        pool, values.size(), 10,
        [&](std::size_t begin, std::size_t end, int) {
          double sum = 0;
          for (std::size_t i = begin; i < end; ++i) {
            sum += values[i] * 1e-3;
          }
          return std::pair<std::size_t, double>(begin, sum);
        },
        [&](std::pair<std::size_t, double>&& block) {
          EXPECT_EQ(block.first, expected_begin);
          expected_begin += 10;
          partial.push_back((partial.empty() ? 0 : partial.back()) + block.second);
        });
    EXPECT_EQ(partial.size(), 101U);
    sums.push_back(std::move(partial));
  }
  EXPECT_EQ(sums[0], sums[1]);
  EXPECT_EQ(sums[0], sums[2]);
}

}  // namespace
