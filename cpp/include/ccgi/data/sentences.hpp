#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "ccgi/data/sentence.hpp"
#include "ccgi/io/text_file.hpp"
#include "ccgi/util/logger.hpp"

namespace ccgi::data {

/// A corpus read from one or more files (CCGInduction.data.Sentences).
///
/// Files hold either CoNLL sentences separated by blank lines or one JSON
/// sentence per line. next() hands out the sentences whose length without
/// punctuation lies within the given bounds and numbers them 0, 1, 2, ...
/// Unless streaming, sentences are kept in memory and a second pass (after
/// reset_index()) returns the same objects. next() is thread-safe.
class Sentences {
 public:
  Sentences(ReadContext context, bool streaming, int shortest, int longest, std::vector<std::string> files,
            util::Logger* logger = nullptr);
  Sentences(ReadContext context, int shortest, int longest, std::vector<std::string> files,
            util::Logger* logger = nullptr)
      : Sentences(context, false, shortest, longest, std::move(files), logger) {}

  /// The next sentence, or nullptr at the end. The pointer stays valid as long
  /// as this object when not streaming; when streaming, until the next call.
  Sentence* next();

  /// Starts the next pass from the first sentence.
  void reset_index();

  /// Reads all remaining sentences into memory.
  void load_into_memory();

  /// Adds a file and restarts reading from the first file.
  void add_file(std::string file);

  /// Number of sentences read so far (every length).
  [[nodiscard]] std::size_t size() const;

  /// All sentences in memory, including those outside the length bounds.
  [[nodiscard]] const std::vector<std::unique_ptr<Sentence>>& all() const { return data_; }

  [[nodiscard]] bool all_data_has_been_read() const { return all_read_; }

  /// Writes every sentence in memory as one JSON object per line.
  void write_to_disk(const std::string& file);

 private:
  Sentence* read_sentence();
  void open_current_file();
  bool read_line(std::string& line);

  ReadContext context_;
  bool streaming_;
  int shortest_;
  int longest_;
  std::vector<std::string> files_;
  util::Logger* logger_;

  mutable std::mutex mutex_;
  std::size_t current_file_ = 0;
  std::unique_ptr<io::LineReader> reader_;
  std::vector<std::unique_ptr<Sentence>> data_;
  std::unique_ptr<Sentence> streamed_;  // the sentence handed out last when streaming
  bool all_read_ = false;
  std::size_t current_index_ = 0;
  int returned_count_ = 0;
};

}  // namespace ccgi::data
