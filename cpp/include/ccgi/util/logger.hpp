#pragma once

#include <chrono>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "ccgi/io/text_file.hpp"

namespace ccgi::util {

/// Experiment log: everything goes to standard output and, when a file was
/// given, to that file as well. Also keeps the named timestamps from which the
/// time-per-action table at the end of a run is built. Thread-safe.
class Logger {
 public:
  /// Logs to standard output only.
  Logger();
  /// Logs to standard output and to `file` (gzip when the name ends in ".gz").
  explicit Logger(const std::filesystem::path& file);

  void log(std::string_view message);
  /// Writes to the log file only.
  void log_only(std::string_view message);
  void logln(std::string_view message);
  /// "%-20s   %s\n" with the value trimmed.
  void logln(std::string_view title, std::string_view value);

  /// Records the start of a named stage.
  void timestamp(std::string name);
  /// Prints the share of the run each stage took.
  void print_times();

  /// Number of items of the current pass; 0 selects the dotted progress style.
  void set_total(int total);
  /// Progress report for item number `count`.
  void stat(int count);
  void percent(int count);

  void close();

  /// Mutes standard output (the file is still written); used by tests.
  void set_echo(bool echo) { echo_ = echo; }

 private:
  std::mutex mutex_;
  std::unique_ptr<io::TextWriter> file_;
  bool echo_ = true;
  int total_ = 0;
  std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
  std::vector<std::string> stamps_;
  std::vector<double> minutes_;
};

}  // namespace ccgi::util
