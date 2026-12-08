#include "ccgi/util/logger.hpp"

#include <algorithm>
#include <cstdio>
#include <format>
#include <map>

#include "ccgi/util/java_text.hpp"

namespace ccgi::util {

Logger::Logger() = default;

Logger::Logger(const std::filesystem::path& file) : file_(std::make_unique<io::TextWriter>(file)) {}

void Logger::log(std::string_view message) {
  const std::scoped_lock lock(mutex_);
  if (echo_) {
    std::fwrite(message.data(), 1, message.size(), stdout);
    std::fflush(stdout);
  }
  if (file_) {
    file_->write(message);
  }
}

void Logger::log_only(std::string_view message) {
  const std::scoped_lock lock(mutex_);
  if (file_) {
    file_->write(message);
  }
}

void Logger::logln(std::string_view message) { log(std::string(message) + "\n"); }

void Logger::logln(std::string_view title, std::string_view value) {
  log(std::format("{:<20}   {}\n", title, java_trim(value)));
}

void Logger::timestamp(std::string name) {
  const std::scoped_lock lock(mutex_);
  stamps_.push_back(std::move(name));
  minutes_.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count() / 60.0);
}

void Logger::print_times() {
  std::vector<std::string> stamps;
  std::vector<double> minutes;
  {
    const std::scoped_lock lock(mutex_);
    stamps = stamps_;
    minutes = minutes_;
  }
  logln("");
  for (std::size_t i = 0; i < stamps.size(); ++i) {
    log_only(std::format("{:<30} {:f}", stamps[i], minutes[i]));
  }
  logln("\nDistribution of Time");

  // Time between a stamp and the next one is charged to the earlier stamp.
  std::map<std::string, double> spent{{"Startup", 0.0}};
  std::string previous = "Startup";
  double previous_time = 0.0;
  int count = 1;
  for (std::size_t i = 0; i < stamps.size(); ++i) {
    std::string stamp = stamps[i];
    if (stamp.find("Map") != std::string::npos) {
      stamp += " " + std::to_string(count);
    }
    if (stamp == "Test") {
      ++count;
    }
    spent.try_emplace(stamp, 0.0);
    spent[previous] += minutes[i] - previous_time;
    previous = stamp;
    previous_time = minutes[i];
  }
  std::vector<std::pair<std::string, double>> rows(spent.begin(), spent.end());
  std::stable_sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
  logln(std::format("{:<30} {:>4} {}", "Action", "%", "  Min"));
  logln("------------------------------------------");
  for (const auto& [label, value] : rows) {
    logln(std::format("{:<30} {:.2f} {:.5f}", label, 100 * value / previous_time, value));
  }
}

void Logger::set_total(int total) {
  const std::scoped_lock lock(mutex_);
  total_ = total;
}

void Logger::stat(int count) {
  int total = 0;
  {
    const std::scoped_lock lock(mutex_);
    total = total_;
  }
  if (total != 0) {
    percent(count);
    return;
  }
  if (count > 0 && count % 100 == 0) {
    log(".");
  }
  if (count > 0 && count % 1000 == 0) {
    log("\t");
  }
  if (count > 0 && count % 10000 == 0) {
    log("\n");
  }
}

void Logger::percent(int count) {
  int total = 0;
  {
    const std::scoped_lock lock(mutex_);
    total = total_;
  }
  if (count % 1000 == 0) {
    // A single item has no meaningful percentage (the Java code divides by zero here).
    const int percent = total > 1 ? static_cast<int>(100.0f * static_cast<float>(count) / static_cast<float>(total - 1)) : 100;
    log("\r" + std::to_string(percent) + "%");
  }
  if (count >= total - 1) {
    log("\r100%\t");
  }
}

void Logger::close() {
  const std::scoped_lock lock(mutex_);
  if (file_) {
    file_->close();
    file_.reset();
  }
}

}  // namespace ccgi::util
