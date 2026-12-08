// Writes what the port computes in the layout of the Java reference data
// (golden/reference/NAME), so that golden/compare.py can compare the two:
//
//   ccgi_golden_export CONFIG OUT_DIR [name=value ...]
//
// Run it from the repository root: paths inside the configurations are
// relative to it. Each phase of the port adds the files it can produce; for
// now these are the settings, the training sentences and the tag set.

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "ccgi/config/configuration.hpp"
#include "ccgi/data/sentences.hpp"
#include "ccgi/data/tagset.hpp"
#include "ccgi/data/word_table.hpp"
#include "ccgi/io/text_file.hpp"
#include "ccgi/util/java_text.hpp"

namespace {

using namespace ccgi;

// Grammar side effects of reading are not part of this phase.
struct NoGrammar : data::GrammarSink {
  void punctuation_tag(std::string_view) override {}
  std::int64_t supertag(std::string_view category, bool) override {
    throw std::runtime_error("corpus with categories is not supported yet: " + std::string(category));
  }
};

class JsonObject {
 public:
  explicit JsonObject(std::string& out) : out_(out) { out_ += '{'; }
  void text(std::string_view name, std::string_view value) {
    key(name);
    util::append_json_string(out_, value);
  }
  void raw(std::string_view name, std::string_view value) {
    key(name);
    out_ += value;
  }
  void integer(std::string_view name, long long value) { raw(name, std::to_string(value)); }
  void boolean(std::string_view name, bool value) { raw(name, value ? "true" : "false"); }
  void close() { out_ += '}'; }

 private:
  void key(std::string_view name) {
    if (!first_) {
      out_ += ',';
    }
    first_ = false;
    util::append_json_string(out_, name);
    out_ += ':';
  }
  std::string& out_;
  bool first_ = true;
};

void write_sentences(const std::filesystem::path& file, data::Sentences& corpus, const config::Configuration& c,
                     const data::Tagset& tagset, const data::WordTable& words) {
  io::TextWriter writer(file);
  while (const data::Sentence* sentence = corpus.next()) {
    std::string tokens = "[";
    for (int i = 0; i < sentence->length_with_punct(); ++i) {
      const data::LexicalToken& token = sentence->get_with_punct(i);
      if (i > 0) {
        tokens += ',';
      }
      JsonObject t(tokens);
      t.text("raw", words.word(token.raw_word()));
      t.text("word", words.word(token.word()));
      t.text("wordId", std::to_string(token.word()));
      t.text("lemma", words.word(token.lemma()));
      t.text("coarse", tagset.name(token.coarse()));
      t.text("fine", tagset.name(token.fine()));
      t.text("universal", tagset.name(token.universal()));
      t.text("induced", tagset.name(token.induced()));
      t.text("tag", tagset.name(token.tag(c.tag_type)));
      t.boolean("punct", tagset.is_punctuation(token.tag(c.tag_type)));
      t.text("fbid", token.fbid());
      t.close();
    }
    tokens += ']';

    std::string line;
    JsonObject s(line);
    s.integer("id", sentence->id);
    s.integer("length", sentence->length());
    s.integer("lengthNoPunct", sentence->length_no_punct());
    s.integer("firstWord", sentence->first_word);
    s.integer("lastWord", sentence->last_word);
    s.boolean("question", sentence->is_question());
    s.boolean("statement", sentence->is_statement());
    s.text("tags", sentence->as_tags(tagset));
    s.raw("tokens", tokens);
    s.close();
    line += '\n';
    writer.write(line);
  }
  writer.close();
  corpus.reset_index();
}

void write_text(const std::filesystem::path& file, std::string_view text) {
  io::TextWriter writer(file);
  writer.write(text);
  writer.close();
}

int run(const std::vector<std::string>& arguments) {
  if (arguments.size() < 2) {
    std::cerr << "usage: ccgi_golden_export CONFIG OUT_DIR [name=value ...]\n";
    return 2;
  }
  std::vector<std::string> settings{arguments[0]};
  settings.insert(settings.end(), arguments.begin() + 2, arguments.end());
  config::Configuration c = config::Configuration::from_arguments(settings);
  const std::filesystem::path out = arguments[1];
  std::filesystem::create_directories(out);

  // The reference settings carry a placeholder for the scratch output folder.
  c.folder = "RUN_FOLDER";
  write_text(out / "Settings.properties", c.settings_text());

  data::Tagset tagset;
  if (c.tagset) {
    tagset.read_tag_mapping(std::filesystem::path(*c.tagset));
  }
  data::WordTable words;
  NoGrammar grammar;
  data::Sentences corpus({c, tagset, words, &grammar}, c.shortest_sentence, c.longest_sentence, c.train_files);
  write_sentences(out / "sentences.jsonl.gz", corpus, c, tagset, words);
  write_text(out / "tagset.txt", tagset.serialize());
  std::cout << corpus.size() << " sentence(s) read, output in " << out.string() << "\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(std::vector<std::string>(argv + 1, argv + argc));
  } catch (const std::exception& error) {
    std::cerr << "ccgi_golden_export: " << error.what() << "\n";
    return 1;
  }
}
