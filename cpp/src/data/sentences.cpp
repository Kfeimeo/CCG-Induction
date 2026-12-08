#include "ccgi/data/sentences.hpp"

#include "ccgi/data/auto_format.hpp"

#include <stdexcept>

#include "ccgi/util/java_text.hpp"

namespace ccgi::data {

Sentences::Sentences(ReadContext context, bool streaming, int shortest, int longest, std::vector<std::string> files,
                     util::Logger* logger)
    : context_(context), streaming_(streaming), shortest_(shortest), longest_(longest), files_(std::move(files)),
      logger_(logger) {
  if (files_.empty()) {
    throw std::invalid_argument("a corpus needs at least one file");
  }
  open_current_file();
}

void Sentences::open_current_file() { reader_ = std::make_unique<io::LineReader>(files_[current_file_]); }

bool Sentences::read_line(std::string& line) { return reader_ && reader_->next(line); }

Sentence* Sentences::read_sentence() {
  if (all_read_ && streaming_) {
    return nullptr;
  }
  if (all_read_) {
    if (current_index_ < data_.size()) {
      return data_[current_index_++].get();
    }
    ++current_index_;
    return nullptr;
  }

  std::string line;
  bool have_line = read_line(line);
  // Blank lines between sentences carry no information. (The reference
  // fails on a blank line here, so no valid corpus depends on them.)
  while (have_line && line.empty()) {
    have_line = read_line(line);
  }
  if (!have_line && current_file_ + 1 < files_.size()) {
    ++current_file_;
    open_current_file();
    have_line = read_line(line);
    while (have_line && line.empty()) {
      have_line = read_line(line);
    }
    if (!have_line) {
      throw std::runtime_error("empty corpus file: " + files_[current_file_]);
    }
  } else if (!have_line) {
    if (logger_ != nullptr) {
      logger_->logln("\n" + std::to_string(returned_count_) + " sentences read from " +
                     util::java_array_to_string(files_));
      logger_->set_total(returned_count_);
    }
    all_read_ = true;
    return nullptr;
  }

  auto sentence = std::make_unique<Sentence>(context_.configuration);
  if (line.front() == '{') {
    sentence->json = JsonSentence::parse(line);
    auto& words = sentence->json->words;
    if (!words) {
      throw std::runtime_error("JSON sentence without words");
    }
    for (std::size_t i = 0; i < words->size(); ++i) {
      sentence->add_word((*words)[i], sentence->json->fbid_for_entity(static_cast<int>(i)), context_);
    }
  } else if (line.front() == 'I') {
    // An AUTO corpus: lines with an ID, each followed by its derivation.
    do {
      if (!util::java_trim(line).empty() && line.front() == '(') {
        sentence = std::make_unique<Sentence>(sentence_from_auto(line, context_));
        break;
      }
    } while (read_line(line));
  } else {
    do {
      if (util::java_trim(line).empty()) {
        break;
      }
      sentence->add_word(line, context_);
    } while (read_line(line));
  }

  if (sentence->length() > 0) {
    sentence->compute_first_and_last(context_.tagset);
    if (streaming_) {
      streamed_ = std::move(sentence);
      return streamed_.get();
    }
    data_.push_back(std::move(sentence));
    ++current_index_;
    return data_.back().get();
  }
  // A sentence without tokens ends the pass, exactly as in the reference.
  // It can only happen when punctuation is ignored and a sentence consists
  // of nothing else.
  return nullptr;
}

Sentence* Sentences::next() {
  const std::scoped_lock lock(mutex_);
  while (Sentence* sentence = read_sentence()) {
    if (sentence->length_no_punct() <= longest_ && sentence->length_no_punct() >= shortest_) {
      sentence->id = returned_count_++;
      if (logger_ != nullptr) {
        logger_->stat(sentence->id);
      }
      return sentence;
    }
  }
  return nullptr;
}

void Sentences::reset_index() {
  const std::scoped_lock lock(mutex_);
  current_index_ = 0;
  returned_count_ = 0;
  if (streaming_) {
    current_file_ = 0;
    all_read_ = false;
    open_current_file();
  }
}

void Sentences::load_into_memory() {
  while (next() != nullptr) {
  }
}

void Sentences::add_file(std::string file) {
  const std::scoped_lock lock(mutex_);
  files_.push_back(std::move(file));
  current_index_ = 0;
  returned_count_ = 0;
  all_read_ = false;
  current_file_ = 0;
  open_current_file();
}

std::size_t Sentences::size() const {
  const std::scoped_lock lock(mutex_);
  return streaming_ ? current_index_ : data_.size();
}

void Sentences::write_to_disk(const std::string& file) {
  io::TextWriter writer(file);
  for (const auto& sentence : data_) {
    sentence->create_json(context_.words, context_.tagset);
    writer.write(sentence->json->to_string() + "\n");
  }
  writer.close();
}

}  // namespace ccgi::data
