// Writes what the port computes in the layout of the Java reference data
// (golden/reference/NAME), so that golden/compare.py can compare the two:
//
//   ccgi_golden_export CONFIG OUT_DIR [name=value ...]
//
// Run it from the repository root: paths inside the configurations are
// relative to it. Each phase of the port adds the files it can produce; for
// now these are the settings, the training sentences, the tag set and the
// grammar after each step of the training regimen up to the first parse.

#include <algorithm>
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
#include "ccgi/grammar/grammar.hpp"
#include "ccgi/grammar/induction.hpp"
#include "ccgi/io/text_file.hpp"
#include "ccgi/util/java_text.hpp"

namespace {

using namespace ccgi;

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

// The lexicon and every rule, one JSON record per line, sorted.
void write_grammar(const std::filesystem::path& file, const grammar::Grammar& g) {
  std::vector<std::string> lines;
  for (const auto& [tag, cats] : g.lex_cats()) {
    std::vector<std::string> names;
    for (const ccg::Category& cat : cats) {
      names.push_back(g.to_string(cat));
    }
    std::sort(names.begin(), names.end());
    std::string list = "[";
    for (const std::string& name : names) {
      if (list.size() > 1) {
        list += ',';
      }
      util::append_json_string(list, name);
    }
    list += ']';
    std::string line;
    JsonObject record(line);
    record.text("kind", "lexicon");
    record.text("tag", g.tagset().name(tag));
    record.raw("cats", list);
    record.close();
    lines.push_back(std::move(line));
  }
  for (const auto& [children, rules] : g.all_rules()) {
    for (const grammar::Rule& rule : rules) {
      std::string line;
      JsonObject record(line);
      record.text("kind", "rule");
      record.text("type", grammar::to_string(rule.type));
      record.text("a", g.pretty(rule.a));
      record.text("aId", std::to_string(rule.a));
      record.text("b", g.pretty(rule.b));
      record.text("bId", std::to_string(rule.b));
      if (rule.is_binary()) {
        record.text("c", g.pretty(rule.c));
        record.text("cId", std::to_string(rule.c));
        record.integer("arity", rule.arity);
        record.text("head", grammar::to_string(rule.head));
      } else {
        record.text("check", grammar::to_string(g.unary_check(rule.a, rule.b)));
      }
      record.close();
      lines.push_back(std::move(line));
    }
  }
  std::sort(lines.begin(), lines.end());
  io::TextWriter writer(file);
  for (const std::string& line : lines) {
    writer.write(line);
    writer.write("\n");
  }
  writer.close();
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
  grammar::Grammar grammar(c, tagset, words);
  data::Sentences corpus({c, tagset, words, &grammar}, c.shortest_sentence, c.longest_sentence, c.train_files);
  write_sentences(out / "sentences.jsonl.gz", corpus, c, tagset, words);
  write_text(out / "tagset.txt", tagset.serialize());
  std::cout << corpus.size() << " sentence(s) read, output in " << out.string() << "\n";

  // The training regimen as far as the port goes: everything before the first parse.
  using config::Action;
  int stage = 0;
  for (const Action action : c.training_regimen) {
    ++stage;
    const std::string name = "grammar." + std::to_string(stage) + "." + std::string(config::to_string(action)) + ".jsonl.gz";
    switch (action) {
      case Action::readTrainingFiles:
        continue;
      case Action::ArgumentModel:
      case Action::HDPArgumentModel:
      case Action::PCFGModel:
      case Action::AAAI12Model:
        if (c.source == config::Training::induction) {
          grammar.init();
        } else {
          grammar.initialized = true;
        }
        break;
      case Action::I: {
        grammar::collect_seeds(grammar);
        const std::vector<data::Pos> tags = tagset.tags();
        const std::set<data::Pos> all(tags.begin(), tags.end());
        while (const data::Sentence* sentence = corpus.next()) {
          grammar::induce_from_tags(grammar, *sentence, all);
        }
        corpus.reset_index();
        grammar.incorporate_new_rules();
        break;
      }
      case Action::IOneToken: {
        grammar::induce_one_token_at_a_time(grammar, corpus, {}, c.one_token_rounds);
        const auto& fresh = grammar.new_lex_cats();
        if (std::any_of(fresh.begin(), fresh.end(), [](const auto& entry) { return !entry.second.empty(); })) {
          grammar.incorporate_new_rules();
        }
        break;
      }
      default:
        return 0;  // parsing and learning are not ported yet
    }
    write_grammar(out / name, grammar);
  }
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
