// Writes what the port computes in the layout of the Java reference data
// (golden/reference/NAME), so that golden/compare.py can compare the two:
//
//   ccgi_golden_export CONFIG OUT_DIR [name=value ...]
//
// Run it from the repository root: paths inside the configurations are
// relative to it. Each phase of the port adds the files it can produce; for
// now these are the settings, the training sentences, the tag set, the
// grammar after each induction step of the training regimen and the parse
// forests of the first parse.

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "ccgi/config/configuration.hpp"
#include "ccgi/data/sentences.hpp"
#include "ccgi/data/tagset.hpp"
#include "ccgi/data/word_table.hpp"
#include "ccgi/grammar/grammar.hpp"
#include "ccgi/grammar/induction.hpp"
#include "ccgi/io/text_file.hpp"
#include "ccgi/parser/chart.hpp"
#include "ccgi/parser/induction_parser.hpp"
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

std::string pad4(int value) {
  std::string digits = std::to_string(value);
  return digits.size() < 4 ? std::string(4 - digits.size(), '0') + digits : digits;
}

std::string item_key(const parser::ChartItem& item, const grammar::Grammar& g) {
  return pad4(item.y - item.x) + "|" + pad4(item.x) + "|" + pad4(item.y) + "|" + g.pretty(item.category) + "|" +
         std::string(grammar::to_string(item.type)) + "|" + std::to_string(item.arity) + "|" +
         std::string(parser::to_string(item.punc));
}

std::string rule_key(const grammar::Rule& rule, const grammar::Grammar& g) {
  std::string key = std::string(grammar::to_string(rule.type)) + " " + g.pretty(rule.a) + " -> " + g.pretty(rule.b);
  if (rule.is_binary()) {
    key += " " + g.pretty(rule.c) + " " + std::to_string(rule.arity) + " " + std::string(grammar::to_string(rule.head));
  }
  return key;
}

// The forest below TOP: items in the order of their keys, back pointers
// sorted. The leaves of the productions of a token are one record.
std::string chart_record(const parser::Chart& chart, const grammar::Grammar& g) {
  std::map<const parser::ChartItem*, std::string> keys;
  std::map<std::string, const parser::ChartItem*> unique;
  std::vector<const parser::ChartItem*> stack{chart.top};
  keys.emplace(chart.top, item_key(*chart.top, g));
  while (!stack.empty()) {
    const parser::ChartItem* item = stack.back();
    stack.pop_back();
    const auto [slot, added] = unique.insert_or_assign(keys.at(item), item);
    static_cast<void>(slot);
    if (!added && !item->children.empty()) {
      throw std::runtime_error("Duplicate chart item " + keys.at(item));
    }
    for (const parser::BackPointer& bp : item->children) {
      for (const parser::ChartItem* child : {bp.left, bp.right}) {
        if (child != nullptr && keys.emplace(child, "").second) {
          keys[child] = item_key(*child, g);
          stack.push_back(child);
        }
      }
    }
  }
  std::map<std::string, int> index;
  for (const auto& [key, item] : unique) {
    const int next = static_cast<int>(index.size());
    index.emplace(key, next);
  }

  std::string items = "[";
  for (const auto& [key, item] : unique) {
    std::vector<std::tuple<std::string, int, int>> bps;
    for (const parser::BackPointer& bp : item->children) {
      bps.emplace_back(rule_key(bp.rule, g), index.at(keys.at(bp.left)),
                       bp.right != nullptr ? index.at(keys.at(bp.right)) : -1);
    }
    std::sort(bps.begin(), bps.end());
    std::string list = "[";
    for (const auto& [rule, left, right] : bps) {
      if (list.size() > 1) {
        list += ',';
      }
      JsonObject bp(list);
      bp.text("rule", rule);
      bp.integer("l", left);
      if (right >= 0) {
        bp.integer("r", right);
      }
      bp.close();
    }
    list += ']';
    if (items.size() > 1) {
      items += ',';
    }
    JsonObject record(items);
    record.integer("x", item->x);
    record.integer("y", item->y);
    record.text("cat", g.pretty(item->category));
    record.text("type", grammar::to_string(item->type));
    record.integer("arity", item->arity);
    record.text("punc", parser::to_string(item->punc));
    record.raw("bps", list);
    record.close();
  }
  items += ']';

  std::string line;
  JsonObject record(line);
  // The reference charts went through Java serialization, which drops the
  // number of the sentence: every record carries 0.
  record.integer("id", 0);
  record.text("tags", chart.sentence().as_tags(g.tagset()));
  record.text("words", chart.sentence().to_string(g.words(), g.tagset()));
  record.raw("parses", util::java_double_to_string(chart.parses));
  record.integer("top", index.at(keys.at(chart.top)));
  record.raw("items", items);
  record.close();
  return line;
}

// One line per parsed sentence, in the order of the lines' text.
void write_forests(const std::filesystem::path& file, const parser::Charts& charts, const grammar::Grammar& g) {
  std::vector<std::string> lines;
  for (const auto& chart : charts) {
    lines.push_back(chart_record(*chart, g));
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
      case Action::B0:
      case Action::B1:
      case Action::B1Mod:
      case Action::B1ModTR:
      case Action::B2:
      case Action::B2Mod:
      case Action::B2ModTR:
      case Action::B3Mod_B2TR_B0Else: {
        const parser::Charts charts = parser::parse_corpus(c, grammar, corpus, action);
        std::cout << charts.size() << " of " << corpus.size() << " sentence(s) parsed with "
                  << config::to_string(action) << "\n";
        write_forests(out / ("forest." + std::to_string(stage) + "." + std::string(config::to_string(action)) +
                             ".jsonl.gz"),
                      charts, grammar);
        write_grammar(out / name, grammar);
        return 0;  // learning is not ported yet
      }
      default:
        return 0;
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
