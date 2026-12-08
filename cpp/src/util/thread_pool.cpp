#include "ccgi/util/thread_pool.hpp"

namespace ccgi::util {

ThreadPool::ThreadPool(int threads) {
  for (int worker = 1; worker < threads; ++worker) {
    workers_.emplace_back([this, worker] { work(worker); });
  }
}

ThreadPool::~ThreadPool() {
  {
    const std::lock_guard lock(mutex_);
    stop_ = true;
  }
  wake_.notify_all();
  for (std::thread& worker : workers_) {
    worker.join();
  }
}

void ThreadPool::run(std::size_t count, const std::function<void(std::size_t, int)>& task) {
  if (count == 0) {
    return;
  }
  {
    const std::lock_guard lock(mutex_);
    task_ = &task;
    next_ = 0;
    count_ = count;
    error_ = nullptr;
    ++generation_;
  }
  if (count > 1) {
    wake_.notify_all();
  }
  drain(0);
  std::unique_lock lock(mutex_);
  done_.wait(lock, [this] { return busy_ == 0; });
  task_ = nullptr;
  if (error_) {
    std::rethrow_exception(std::exchange(error_, nullptr));
  }
}

void ThreadPool::work(int worker) {
  std::size_t seen = 0;
  while (true) {
    {
      std::unique_lock lock(mutex_);
      wake_.wait(lock, [&] { return stop_ || (generation_ != seen && next_ < count_); });
      if (stop_) {
        return;
      }
      seen = generation_;
    }
    drain(worker);
  }
}

// Takes indices until there are none left.
void ThreadPool::drain(int worker) {
  std::unique_lock lock(mutex_);
  ++busy_;
  while (task_ != nullptr && next_ < count_) {
    const std::size_t index = next_++;
    const auto* task = task_;
    lock.unlock();
    try {
      (*task)(index, worker);
      lock.lock();
    } catch (...) {
      lock.lock();
      if (!error_) {
        error_ = std::current_exception();
      }
      next_ = count_;
    }
  }
  if (--busy_ == 0) {
    done_.notify_all();
  }
}

}  // namespace ccgi::util
