#include "ccgi/tools/tools.hpp"

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <map>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "../evaluation/detail.hpp"
#include "ccgi/ccg/category.hpp"
#include "ccgi/config/configuration.hpp"
#include "ccgi/data/auto_format.hpp"
#include "ccgi/data/json_format.hpp"
#include "ccgi/data/tagset.hpp"
#include "ccgi/data/word_table.hpp"
#include "ccgi/grammar/rule.hpp"
#include "ccgi/io/text_file.hpp"
#include "ccgi/parser/dependencies.hpp"
#include "ccgi/util/java_text.hpp"

namespace ccgi::tools {

namespace {

using grammar::RuleType;

void replace_all(std::string& text, std::string_view from, std::string_view to) {
  for (std::size_t at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size())) {
    text.replace(at, from.size(), to);
  }
}

// ---------------------------------------------------------------- TeX

// The macro of a rule over `span` words (Chart.Type).
std::string tex_rule(RuleType type, int span) {
  const std::string s = std::to_string(span);
  switch (type) {
    case RuleType::FW_APPLY:
      return "\\fapply{" + s + "}";
    case RuleType::FW_COMPOSE:
    case RuleType::FW_2_COMPOSE:
    case RuleType::FW_3_COMPOSE:
      return "\\fcomp{" + s + "}";
    case RuleType::FW_XCOMPOSE:
      return "\\fxcomp{" + s + "}";
    case RuleType::BW_APPLY:
      return "\\bapply{" + s + "}";
    case RuleType::BW_COMPOSE:
    case RuleType::BW_2_COMPOSE:
    case RuleType::BW_3_COMPOSE:
      return "\\bcomp{" + s + "}";
    case RuleType::BW_XCOMPOSE:
      return "\\bxcomp{" + s + "}";
    case RuleType::TYPE_TOP:
      return "\\comb{" + s + "}{TOP}";
    case RuleType::FW_PUNCT:
    case RuleType::BW_PUNCT:
      return "\\comb{" + s + "}{> punc}";
    case RuleType::FW_CONJOIN:
      return "\t&";
    case RuleType::BW_CONJOIN:
      return "\\conj{" + s + "}";
    case RuleType::FW_TYPERAISE:
      return "\\ftype{" + s + "}";
    case RuleType::BW_TYPERAISE:
      return "\\btype{" + s + "}";
    case RuleType::TYPE_CHANGE:
      return "\\comb{" + s + "}{TC}";
    default:
      return "";
  }
}

// What a span shows, bottom up: the name of a rule and the category it
// gives, again and again where unary rules follow (Chart.buildTeXCells).
using Cells = std::vector<std::vector<std::vector<std::string>>>;

void fill_cells(const parser::Tree& tree, const grammar::Grammar& grammar, Cells& cells) {
  if (tree.left && tree.left->left) {
    fill_cells(*tree.left, grammar, cells);
  }
  if (tree.left && tree.right) {
    fill_cells(*tree.right, grammar, cells);
  }
  if (!tree.rule) {
    throw std::runtime_error("a node of the derivation has no rule");
  }
  std::string category = grammar.pretty(tree.category);
  replace_all(category, "\\.", "\\");
  replace_all(category, "/.", "/");
  replace_all(category, "\\", "\\bs ");
  std::vector<std::string>& cell = cells.at(static_cast<std::size_t>(tree.x)).at(static_cast<std::size_t>(tree.y));
  cell.emplace_back(grammar::to_string(tree.rule->type));
  cell.push_back(std::move(category));
}

// The word as the slide shows it: numbers as they were written.
std::string shown_word(const data::Sentence& sentence, int index, const grammar::Grammar& grammar) {
  const data::LexicalToken& token = sentence.get(index);
  const data::Tagset& tagset = grammar.tagset();
  const bool number = tagset.name(token.universal()) == "NUM" ||
                      tagset.name(token.tag(grammar.configuration().tag_type)) == "CD";
  return tex_escape(grammar.words().word(number ? token.raw_word() : token.word()));
}

}  // namespace

std::string tex_escape(std::string_view text) {
  std::string out;
  for (const char c : text) {
    switch (c) {
      case '$':
        out += "\\$";
        break;
      case '_':
        out += "\\_";
        break;
      case '%':
        out += "\\%";
        break;
      case '&':
        out += "\\&";
        break;
      case '#':
        out += "\\#";
        break;
      case '^':
        out += "caret";
        break;
      case '{':
        out += "\\$\\{\\$";
        break;
      case '}':
        out += "\\$\\}\\$";
        break;
      default:
        out += c;
    }
  }
  return out;
}

std::string tex_header(const config::Configuration& configuration) {
  std::string out = "\\documentclass[11pt]{beamer}\n"
                    "\\usetheme{default}\n"
                    "\\usepackage{ccg}\n"
                    "\\usepackage[utf8x]{inputenc}\n"
                    "\\usepackage[T1]{fontenc}\n";
  if (configuration.tex_language == "chinese") {
    out += "\\usepackage{CJK}\n"
           "\\newcommand{\\chinese}{\\begin{CJK}{UTF8}{gbsn}}\n"
           "\\newcommand{\\stopchinese}{\\end{CJK}}\n";
  }
  out += "\\geometry{top=1mm, bottom=1mm, left=1mm, right=1mm}\n"
         "\\usepackage{adjustbox}\n"
         "\\begin{document}\n";
  return out;
}

std::string tex_footer() { return "\\end{document}"; }

std::string tex_frame(const parser::Tree& tree, const data::Sentence& sentence, const grammar::Grammar& grammar) {
  const int length = sentence.length();
  const auto n = static_cast<std::size_t>(length);
  Cells cells(n, std::vector<std::vector<std::string>>(n));
  fill_cells(tree, grammar, cells);

  const bool chinese = grammar.configuration().tex_language == "chinese";
  std::string out = "\\begin{frame}\\centering\n"
                    "\\adjustbox{max height=\\dimexpr\\textheight-5.5cm\\relax,\n"
                    "           max width=\\textwidth}{\n";
  out += "\\deriv{" + std::to_string(length) + "}{\n";
  for (int i = 0; i < length; ++i) {
    if (i > 0) {
      out += "& ";
    }
    out += chinese ? "\\text{\\chinese " : "{\\rm ";
    out += shown_word(sentence, i, grammar);
    out += chinese ? "\\stopchinese}" : "}";
  }
  out += "\\\\\n";
  for (int i = 0; i < length; ++i) {
    out += i == 0 ? "\\uline{1}" : "& \\uline{1}";
  }
  out += "\\\\\n";

  // A row of rules, then a row of the categories they give; spans of one
  // word first. A span with unary rules on top takes more than two rows,
  // and the rows of its width are gone through again for them.
  for (int s = 0; s < length; ++s) {
    bool again = true;
    while (again) {
      again = false;
      int covered = 0;  // columns the last entry still spans
      for (int i = 0; i < length - s; ++i) {
        std::vector<std::string>& steps = cells[static_cast<std::size_t>(i)][static_cast<std::size_t>(i + s)];
        if (!steps.empty()) {
          const std::string first = std::move(steps.front());
          steps.erase(steps.begin());
          if (steps.size() % 2 == 0) {  // a category: its rule was shown in the row above
            out += "\\mc{" + std::to_string(s + 1) + "}{\\it " + tex_escape(first) + "}";
            covered = s;
          } else {
            const RuleType type = grammar::rule_type_from_string(first).value();
            out += tex_rule(type, s + 1);
            if (type == RuleType::FW_CONJOIN) {
              steps.erase(steps.begin());  // X[conj] is not shown
            } else {
              covered = s;
            }
          }
          if (!steps.empty()) {
            again = true;
          }
        }
        if (i == length - s - 1) {
          out += "\\\\\n";
        } else if (covered == 0) {
          out += "\t&";
        } else {
          covered -= 1;
        }
      }
    }
  }
  out += "}";
  return out + "}\n\\end{frame}\n";
}


// ---------------------------------------------------------------- ConvertFromAUTO

int convert_from_auto(const std::vector<std::string>& arguments, std::ostream& out, std::ostream& /*err*/) {
  if (arguments.empty()) {
    out << "Dear user, please provide some additional information:\n"
           "ccgi_tools ConvertFromAUTO Config.txt\n"
           "Params to set:\n"
           "AUTOFileToConvert=<FileOfStrings>\n"
           "ConvertAUTO=PARG/CONLL/TEX\n";
    return 0;
  }
  const config::Configuration c = config::Configuration::from_arguments(arguments);
  if (!c.tagset) {
    throw std::runtime_error("TAGSET is not set");
  }
  if (!c.auto_file_to_convert) {
    throw std::runtime_error("AUTOFileToConvert is not set");
  }
  data::Tagset tagset;
  tagset.read_tag_mapping(std::filesystem::path(*c.tagset));
  data::WordTable words;
  grammar::Grammar grammar(c, tagset, words);
  const data::ReadContext context{c, tagset, words, &grammar};

  const std::string& filename = *c.auto_file_to_convert;
  const std::string extension = "." + util::java_to_lower(config::to_string(c.convert_auto));
  std::string name = filename;
  if (name.find("gz") != std::string::npos) {
    replace_all(name, ".gz", extension + ".gz");
  } else {
    name += extension;
  }
  io::LineReader reader{std::filesystem::path(filename)};
  io::TextWriter writer{std::filesystem::path(name)};
  int count = 0;
  for (std::string line; reader.next(line);) {
    if (line.starts_with("ID")) {
      continue;
    }
    data::Sentence sentence = data::sentence_from_auto(line, context);
    const std::unique_ptr<parser::Tree> tree = parser::tree_from_auto(line, grammar);
    std::string output;
    switch (c.convert_auto) {
      case config::AutoConversion::PARG:
        parser::feature_structure(*tree, ccg::DepType::CCG, grammar);
        sentence.create_json(words, tagset);
        output = sentence.json->parg_string(parser::ccg_dependencies(*tree, sentence, grammar));
        break;
      case config::AutoConversion::CONLL:
        parser::feature_structure(*tree, ccg::DepType::CoNLL, grammar);
        sentence.create_json(words, tagset);
        output = sentence.json->conll_string(parser::conll_dependencies(*tree, sentence, grammar)) + "\n";
        break;
      case config::AutoConversion::TEX:
        if (count == 0) {
          writer.write(tex_header(c));
        }
        output = tex_frame(*tree, sentence, grammar);
        break;
    }
    writer.write(output + "\n");
    ++count;
    if (count % 100 == 0) {
      out << '.';
    }
    if (count % 1000 == 0) {
      out << '\t';
    }
    if (count % 10000 == 0) {
      out << '\n';
    }
  }
  if (c.convert_auto == config::AutoConversion::TEX) {
    writer.write(tex_footer());
  }
  writer.close();
  out << "Converted " << filename << "\tto\t" << name << '\n';
  return 0;
}

// ---------------------------------------------------------------- JSONFormat

int json_format(const std::vector<std::string>& arguments, std::ostream& out, std::ostream& err) {
  if (arguments.size() < 2) {
    out << "Please provide input format:  AUTO, CONLL, NAACL\n"
           "Please provide input format a list of files\n";
    return 0;
  }
  const std::string& type = arguments[0];
  if (type != "AUTO" && type != "CONLL" && type != "NAACL" && type != "PARG") {
    throw std::invalid_argument("No input format " + type + ": AUTO, CONLL or NAACL");
  }
  for (std::size_t i = 1; i < arguments.size(); ++i) {
    const std::string& file = arguments[i];
    out << "Converting: " << file << std::flush;
    if (type == "PARG") {
      err << "PARG is not currently supported\n";
      return 0;
    }
    std::vector<data::JsonSentence> input = type == "AUTO" ? data::JsonSentence::read_auto(file)
                                                            : data::JsonSentence::read_conll(file, type == "NAACL");
    // Java cuts the name at the first "gz" with any character before it, also inside a folder's name.
    const std::string name = file.ends_with(".gz") ? file.substr(0, file.size() - 3) : file;
    io::TextWriter writer{std::filesystem::path(name + ".json.gz")};
    for (const data::JsonSentence& sentence : input) {
      writer.write(sentence.to_json() + "\n");
    }
    writer.close();
    out << "\t\t" << input.size() << " sentences\n";
  }
  return 0;
}

// ---------------------------------------------------------------- ComputeLexicon

namespace {

// Counts by name, in the order the names were first seen.
class Counter {
 public:
  void add(const std::string& name, long amount) {
    const auto [at, fresh] = index_.try_emplace(name, entries_.size());
    if (fresh) {
      entries_.emplace_back(name, 0);
    }
    entries_[at->second].second += amount;
  }
  /// Most frequent first; equal counts stay in the order of first sight.
  [[nodiscard]] std::vector<std::pair<std::string, long>> sorted() const {
    std::vector<std::pair<std::string, long>> result = entries_;
    std::stable_sort(result.begin(), result.end(),
                     [](const auto& a, const auto& b) { return a.second > b.second; });
    return result;
  }

 private:
  std::vector<std::pair<std::string, long>> entries_;
  std::unordered_map<std::string, std::size_t> index_;
};

struct Lexicon {
  Counter totals;
  std::unordered_map<std::string, Counter> categories;

  // The leaves of a derivation: (<L category tag tag word annotation>).
  void add(const std::string& derivation, long score) {
    const std::vector<std::string> leaves = util::java_split(derivation, "(<L");
    for (std::size_t i = 1; i < leaves.size(); ++i) {
      const std::vector<std::string> chunk = util::java_split_whitespace(leaves[i]);
      const std::string tag = chunk.at(2) + "_" + chunk.at(4);
      categories[tag].add(chunk.at(1), score);
      totals.add(tag, score);
    }
  }
};

std::string cell(std::string_view text, std::size_t width) {
  std::string out;
  util::pad_right(out, text, width);
  return out;
}

}  // namespace

int compute_lexicon(const std::vector<std::string>& arguments, std::ostream& out, std::ostream& err) {
  if (arguments.empty()) {
    err << "ccgi_tools ComputeLexicon <JSON file>\n";
    return 1;
  }
  Lexicon lexicon;
  io::LineReader reader{std::filesystem::path(arguments[0])};
  const std::string_view marker = "Valid Gold Parses:";
  for (std::string line; reader.next(line);) {
    try {
      if (line.find("Valid Gold") != std::string::npos) {
        const std::vector<std::string> parts = util::java_split(line, marker);
        const data::JsonSentence json = data::JsonSentence::parse(parts.at(1));
        if (json.gold_syn_pars) {
          for (const data::JsonParse& parse : *json.gold_syn_pars) {
            lexicon.add(parse.syn_par.value(), static_cast<long>(parse.score));
          }
        }
      } else {
        const data::JsonSentence json = data::JsonSentence::parse(line);
        if (json.syn_pars) {
          std::size_t parses = 0;
          for (const data::JsonParse& parse : *json.syn_pars) {
            if (parses >= 25) {
              break;
            }
            lexicon.add(parse.syn_par.value(), 1);
            ++parses;
          }
        }
      }
    } catch (const std::exception&) {
      // Java gives up on such a line as well (and, outside of the log format, on the thread that read it).
    }
  }

  const std::vector<std::pair<std::string, long>> tags = lexicon.totals.sorted();
  double grand_total = 0;
  for (const auto& [tag, total] : tags) {
    grand_total += static_cast<double>(total);
  }
  double grand_cumulative = 0;
  bool quarter = false;
  bool half = false;
  bool three_quarters = false;
  const char* const rule = "---------------------------------------\n";
  for (const auto& [tag, total] : tags) {
    out << cell(tag, 20) << "   " << cell(std::to_string(total), 10) << '\n';
    double cumulative = 0;
    bool ninety = false;
    bool ninety_nine = false;
    bool ninety_nine_nine = false;
    for (const auto& [category, count] : lexicon.categories.at(tag).sorted()) {
      const double share = static_cast<double>(count) / static_cast<double>(total);
      cumulative += share;
      out << "        " << cell(category, 20) << "    " << cell(std::to_string(count), 10) << "    "
          << cell(util::java_fixed(share, 5), 7) << '\n';
      if (!ninety && cumulative > 0.90) {
        out << rule;
        ninety = true;
      }
      if (!ninety_nine && cumulative > 0.99) {
        out << rule;
        ninety_nine = true;
      }
      if (!ninety_nine_nine && cumulative > 0.999) {
        out << rule;
        ninety_nine_nine = true;
      }
    }
    grand_cumulative += static_cast<double>(total) / grand_total;
    out << '\n';
    if (grand_cumulative > 0.25 && !quarter) {
      out << "##########  ########## 25% ########## ##########\n\n";
      quarter = true;
    }
    if (grand_cumulative > 0.5 && !half) {
      out << "##########  ########## 50% ########## ##########\n\n";
      half = true;
    }
    if (grand_cumulative > 0.75 && !three_quarters) {
      out << "##########  ########## 75% ########## ##########\n\n";
      three_quarters = true;
    }
  }
  return 0;
}


// ---------------------------------------------------------------- FromModelAndCorpusToLexicon

int model_and_corpus_to_lexicon(const std::vector<std::string>& arguments, std::ostream& out, std::ostream& err) {
  if (arguments.size() < 2) {
    err << "ccgi_tools FromModelAndCorpusToLexicon <model> <JSON corpus> [output, default NewLexicon.txt.gz]\n";
    return 1;
  }
  using evaluation::detail::JavaMap;
  // Lines of the model with six fields: _ ?:category _ _ ?:word probability.
  JavaMap<JavaMap<double>> conditional;  // word -> category -> p(category | word)
  {
    io::LineReader reader{std::filesystem::path(arguments[0])};
    for (std::string line; reader.next(line);) {
      const std::vector<std::string> fields = util::java_split_whitespace(line);
      if (fields.size() == 6) {
        if (fields[1].size() < 2 || fields[4].size() < 2) {
          throw std::runtime_error("no category or word in the line of the model: " + line);
        }
        conditional[util::java_to_lower(fields[4].substr(2))][fields[1].substr(2)] =
            util::java_parse_double(fields[5]);
      }
    }
  }

  // The corpus: how often a word occurs and the cluster it has where it is first seen.
  JavaMap<int> tokens;
  std::unordered_map<std::string, std::string> cluster_of;
  {
    io::LineReader reader{std::filesystem::path(arguments[1])};
    for (std::string line; reader.next(line);) {
      const data::JsonSentence json = data::JsonSentence::parse(line);
      if (!json.words) {
        throw std::runtime_error("a sentence of the corpus has no words: " + line);
      }
      for (const data::JsonWord& word : *json.words) {
        if (!word.word) {
          err << line << '\n';
          throw std::runtime_error("a word of the corpus has no form");
        }
        const std::string form = util::java_to_lower(*word.word);
        if (tokens.find(form) == nullptr) {
          cluster_of[form] = word.cluster.value_or("null");
        }
        tokens[form] += 1;
      }
    }
  }

  // Expected counts of the categories of a cluster, then their shares.
  JavaMap<JavaMap<double>> accumulated;
  for (const std::string& word : tokens.keys()) {
    JavaMap<double>& of_cluster = accumulated[cluster_of.at(word)];
    if (const JavaMap<double>* categories = conditional.find(word)) {  // unknown words are left out
      for (const std::string& category : categories->keys()) {
        of_cluster[category] += tokens.get(word) * categories->get(category);
      }
    }
  }
  const std::vector<std::string> clusters = accumulated.keys();
  for (const std::string& cluster : clusters) {
    JavaMap<double>& of_cluster = accumulated[cluster];
    double total = 0;
    for (const std::string& category : of_cluster.keys()) {
      total += of_cluster.get(category);
    }
    for (const std::string& category : of_cluster.keys()) {
      of_cluster[category] /= total;
    }
  }

  ccg::Atoms atoms;
  const ccg::Category n = ccg::parse_category("N", atoms).value();
  const ccg::Category s_back_n = ccg::parse_category("S\\N", atoms).value();
  const ccg::Category s_for_n = ccg::parse_category("S/N", atoms).value();
  const auto verbal = [&](const ccg::Category& category) { return category == s_back_n || category == s_for_n; };

  io::TextWriter writer{std::filesystem::path(arguments.size() > 2 ? arguments[2] : "NewLexicon.txt.gz")};
  int total = 0;
  for (const std::string& cluster : clusters) {
    const JavaMap<double>& of_cluster = accumulated[cluster];
    std::vector<std::pair<std::string, double>> shares;
    for (const std::string& category : of_cluster.keys()) {
      shares.emplace_back(category, of_cluster.get(category));
    }
    std::stable_sort(shares.begin(), shares.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    double noun = 0;
    double verb = 0;
    for (const auto& [name, share] : shares) {
      if (share > 0.001) {
        writer.write("1  " + evaluation::detail::fixed_left(share, 10, 6) + "   " + cell(name, 20) + "    " +
                     cell(cluster, 5) + "\n");
        // Java stops here, in the middle of the file, when it cannot read the category.
        const std::optional<ccg::Category> category = ccg::parse_category(name, atoms);
        if (!category) {
          continue;
        }
        if (*category == n) {
          noun += share;
        }
        // A verb, or what takes one or two more arguments to become one.
        const ccg::Category* result = category->direction() == ccg::Direction::None ? nullptr : &category->result();
        const ccg::Category* inner =
            result == nullptr || result->direction() == ccg::Direction::None ? nullptr : &result->result();
        if (verbal(*category) || (result != nullptr && verbal(*result)) || (inner != nullptr && verbal(*inner))) {
          verb += share;
        }
      }
    }
    out << cell(cluster, 5) << "  " << (noun >= 0.001 ? "noun" : "") << "  " << (verb >= 0.001 ? "verb top" : "")
        << '\n';
    total += 1;
  }
  writer.close();
  out << "0 / " << total << '\n';
  return 0;
}

}  // namespace ccgi::tools
