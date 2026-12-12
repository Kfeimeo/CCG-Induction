#include <cmath>
#include <filesystem>
#include <map>
#include <optional>
#include <ostream>

#include "ccgi/ccg/category.hpp"
#include "ccgi/data/auto_format.hpp"
#include "ccgi/data/json_format.hpp"
#include "ccgi/evaluation/evaluation.hpp"
#include "ccgi/io/text_file.hpp"
#include "../util/java_report.hpp"
#include "detail.hpp"

namespace ccgi::evaluation {

namespace {

using data::JsonSentence;
using util::report::fixed_left;
using util::report::fixed_right;
using util::report::JavaMap;
using util::report::left;
using util::report::right;

std::vector<std::string> lines_of(const std::string& file) {
  std::vector<std::string> lines;
  io::LineReader reader{std::filesystem::path(file)};
  std::string line;
  while (reader.next(line)) {
    lines.push_back(line);
  }
  return lines;
}

bool names_json(const std::string& file) { return util::java_to_lower(file).find("json") != std::string::npos; }

bool starts(std::string_view line, std::string_view prefix) { return line.substr(0, prefix.size()) == prefix; }

// ------------------------------------------------------------ dependencies

std::vector<Graph> gold_json_graphs(const std::string& file) {
  std::vector<Graph> graphs;
  for (const JsonSentence& json : JsonSentence::read_json(file)) {
    Graph graph(json.length_no_punct());
    if (json.syn_pars && !json.syn_pars->empty() && json.syn_pars->front().dep_parse) {
      const auto& deps = *json.syn_pars->front().dep_parse;
      // The last one holds the supertags.
      for (std::size_t i = 0; i + 1 < deps.size(); ++i) {
        if (deps[i]) {
          graph.add_edge(deps[i]->dependent, deps[i]->head, deps[i]->category.value_or(""), deps[i]->slot,
                         EdgeType::CANDC);
        }
      }
    }
    graphs.push_back(std::move(graph));
  }
  return graphs;
}

std::vector<std::vector<Graph>> system_json_graphs(const std::string& file) {
  std::vector<std::vector<Graph>> graphs;
  for (const JsonSentence& json : JsonSentence::read_json(file)) {
    std::vector<Graph> parses;
    if (json.syn_pars && !json.syn_pars->empty() && json.syn_pars->front().dep_parse) {
      for (const data::JsonParse& parse : *json.syn_pars) {
        Graph graph(json.length_no_punct());
        if (parse.dep_parse) {
          for (const std::optional<data::PargDep>& dep : *parse.dep_parse) {
            if (dep) {
              graph.add_edge(dep->dependent, dep->head, dep->category.value_or(""), dep->slot, EdgeType::PARG);
            }
          }
        }
        parses.push_back(std::move(graph));
      }
    } else {
      parses.emplace_back(json.length_no_punct());
    }
    graphs.push_back(std::move(parses));
  }
  return graphs;
}

// A PARG file: <s ...>, one line per dependency, <\s>.
std::vector<Graph> parg_graphs(const std::string& file) {
  std::vector<Graph> graphs;
  Graph current(-1);
  for (const std::string& line : lines_of(file)) {
    if (starts(line, "<s")) {
      current = Graph(-1);
    } else if (starts(line, "<\\")) {
      graphs.push_back(current);
    } else if (!util::java_trim(line).empty()) {
      current.add_edge(line, EdgeType::PARG);
    }
  }
  return graphs;
}

std::vector<Graph> conll_gold_graphs(const std::string& file, int max_length, std::ostream& out) {
  std::vector<Graph> graphs;
  int edges = 0;
  Graph current(-1);
  for (const std::string& line : lines_of(file)) {
    if (util::java_trim(line).empty()) {
      // A blank line ends a sentence.
      if (static_cast<int>(current.edges.size()) <= max_length) {
        edges += static_cast<int>(current.edges.size());
        graphs.push_back(current);
      }
      current = Graph(-1);
    } else {
      const std::vector<std::string> split = util::java_split_whitespace(line);
      if (split.size() < 6) {
        throw EvaluationError("Too few columns: " + line);
      }
      if (split[5] != ".") {  // no edges of punctuation
        current.add_edge(line, EdgeType::CONLL);
      }
    }
  }
  out << "Gold edges " << edges << "\t sents " << graphs.size() << '\n';
  return graphs;
}

std::vector<std::vector<Graph>> conll_system_graphs(const std::string& file, int max_length, std::ostream& out) {
  std::vector<std::vector<Graph>> graphs;
  int edges = 0;
  for (const JsonSentence& json : JsonSentence::read_json(file)) {
    if (json.length_no_punct() > max_length) {
      continue;
    }
    std::vector<Graph> parses;
    if (json.syn_pars) {
      bool first = true;
      for (const data::JsonParse& parse : *json.syn_pars) {
        Graph graph(json.length_no_punct());
        if (!parse.conll_parse) {
          throw EvaluationError("A parse of " + file + " has no conllParse");
        }
        for (const std::optional<data::CoNLLDep>& dep : *parse.conll_parse) {
          if (!dep || dep->index < 1 || !json.words || static_cast<std::size_t>(dep->index) > json.words->size()) {
            throw EvaluationError("A dependency of " + file + " names no word");
          }
          if ((*json.words)[static_cast<std::size_t>(dep->index) - 1].upos != std::optional<std::string>(".")) {
            edges += first ? 1 : 0;
            graph.add_edge(dep->index, dep->head, dep->label.value_or(""), -1, EdgeType::CONLL);
          }
        }
        parses.push_back(std::move(graph));
        first = false;
      }
    } else {
      parses.emplace_back(json.length_no_punct());
    }
    graphs.push_back(std::move(parses));
  }
  out << "Syst edges " << edges << "\t sents " << graphs.size() << '\n';
  return graphs;
}

// --------------------------------------------------------------- supertags

using Tags = std::vector<std::string>;

Tags gold_auto_to_cats(std::string_view derivation) {
  Tags cats = data::auto_to_cats(derivation);
  for (std::string& cat : cats) {
    cat = ccg::drop_arg_no_feats(cat);
  }
  return cats;
}

bool is_punctuation_word(const std::string& word) {
  static const std::vector<std::string> marks{"-RRB-", "-RCB-", "RRB", "-LRB-", "-LCB-", "LRB", ".",  ",",  ":",  ";",
                                              "!",     "?",     "#",   "$",     "US$",   "C$",  "HK$", "-", "--", "..."};
  return std::find(marks.begin(), marks.end(), word) != marks.end();
}

bool is_punctuation_category(const std::string& category) {
  static const std::vector<std::string> marks{"-RRB-", "-RCB-", "RRB", "-LRB-", "-LCB-", "LRB", ".", ",", ":",
                                              ";",     "!",     "?",   "-",     "#",     "$",   "--", "..."};
  return std::find(marks.begin(), marks.end(), category) != marks.end();
}

std::vector<Tags> gold_auto_tags(const std::string& file, const Arguments& a) {
  std::vector<Tags> gold;
  for (const std::string& line : lines_of(file)) {
    if (starts(line, "(")) {
      Tags cats = gold_auto_to_cats(line);
      if (a.remove_punct) {
        const Tags words = data::auto_to_words(line, config::AutoType::CCGBANK);
        Tags kept;
        for (std::size_t i = 0; i < words.size(); ++i) {
          if (!is_punctuation_word(words[i]) && !is_punctuation_category(cats.at(i))) {
            kept.push_back(cats[i]);
          }
        }
        cats = std::move(kept);
      }
      gold.push_back(std::move(cats));
    } else if (line.find("NUMPARSE=0") != std::string::npos) {
      gold.emplace_back();
    }
  }
  return gold;
}

std::vector<Tags> gold_json_tags(const std::string& file) {
  std::vector<Tags> gold;
  for (const JsonSentence& json : JsonSentence::read_json(file)) {
    if (!json.syn_pars || json.syn_pars->empty() || !json.syn_pars->front().syn_par) {
      gold.emplace_back();
    } else {
      gold.push_back(gold_auto_to_cats(*json.syn_pars->front().syn_par));
    }
  }
  return gold;
}

// A text file of the system: a line that starts with S, F or I opens a
// sentence, the derivations follow.
std::vector<std::vector<Tags>> system_auto_tags(const std::string& file) {
  std::vector<std::vector<Tags>> system;
  for (const std::string& line : lines_of(file)) {
    if (util::java_trim(line).empty()) {
      continue;
    }
    if (line[0] == 'S' || line[0] == 'F' || line[0] == 'I') {
      system.emplace_back();
      if (line[0] == 'F') {
        system.back().emplace_back();
      }
      if (line.find("-Infinity") != std::string::npos) {
        system.back().emplace_back();
      }
    } else {
      if (system.empty()) {
        throw EvaluationError("A derivation of " + file + " belongs to no sentence");
      }
      system.back().push_back(gold_auto_to_cats(line));
    }
  }
  return system;
}

std::vector<std::vector<Tags>> system_json_tags(const std::string& file, const Arguments& a, std::vector<int>& lengths) {
  std::vector<std::vector<Tags>> system;
  for (const JsonSentence& json : JsonSentence::read_json(file)) {
    lengths.push_back(json.length_no_punct());
    system.emplace_back();
    if (!json.syn_pars) {
      system.back().emplace_back();
      continue;
    }
    for (const data::JsonParse& parse : *json.syn_pars) {
      Tags cats = data::auto_to_cats(parse.syn_par.value_or(""));
      if (a.remove_punct) {
        Tags kept;
        for (std::size_t i = 0; i < cats.size(); ++i) {
          if (json.words.value().at(i).upos != std::optional<std::string>(".")) {
            kept.push_back(cats[i]);
          }
        }
        cats = std::move(kept);
      }
      system.back().push_back(std::move(cats));
    }
  }
  return system;
}

Tags remove_quotes(const Tags& original) {
  Tags kept;
  for (const std::string& tag : original) {
    if (tag != "``" && tag != "''" && tag != "'" && tag != "`") {
      kept.push_back(tag);
    }
  }
  return kept;
}

int matches(const Tags& gold, Tags system, std::ostream& out) {
  if (system.empty() || gold.empty()) {
    return 0;
  }
  if (system.size() != gold.size()) {
    system = remove_quotes(system);  // the system may have kept quotation marks
    if (system.size() != gold.size()) {
      out << util::java_array_to_string(system) << '\n' << util::java_array_to_string(gold) << '\n';
      throw EvaluationError("Lengths don't match: " + std::to_string(system.size()) + '\t' +
                            std::to_string(gold.size()));
    }
  }
  int score = 0;
  for (std::size_t i = 0; i < gold.size(); ++i) {
    const std::string& s = system[i];
    if (gold[i] != "RQU") {
      score += s == gold[i] ? 1 : 0;
    } else if (s == "\"" || (s != "''" && s != "'" && s != "``" && s != "`")) {
      score += 1;
    }
  }
  return score;
}

using Confusion = JavaMap<JavaMap<int>>;

void add_counts(const Tags* example, const Tags& gold, JavaMap<int>& counts, Confusion* confusion) {
  if (example == nullptr || example->empty() || gold.empty()) {
    return;
  }
  for (std::size_t i = 0; i < gold.size(); ++i) {
    if (gold[i] == example->at(i)) {
      counts[gold[i]] += 1;
    }
    if (confusion != nullptr) {
      (*confusion)[gold[i]][example->at(i)] += 1;
    }
  }
}

void add_counts(const Tags* tags, JavaMap<int>& counts) {
  if (tags == nullptr) {
    return;
  }
  for (const std::string& tag : *tags) {
    counts[tag] += 1;
  }
}

void print_confusion(const Confusion& matrix, const std::vector<detail::Scored>& vals, std::ostream& out,
                     std::ostream& err) {
  bool wide = false;
  for (const detail::Scored& pair : vals) {
    wide = wide || pair.content.size() >= 16;
    const std::size_t width = wide ? 25 : 15;
    out << left(pair.content, width) << " \t" << right(std::to_string(static_cast<int>(pair.value)), 6) << " \t";
    const JavaMap<int>* row = matrix.find(pair.content);
    if (row == nullptr) {
      err << "Missing: " << pair.content << '\n';
      continue;
    }
    const std::vector<std::string> keys = row->keys();
    double sum = 0;
    for (const std::string& key : keys) {
      sum += row->get(key);
    }
    std::vector<detail::Scored> confused;
    for (const std::string& key : keys) {
      confused.push_back({key, row->get(key) / sum});
    }
    detail::sort_scored(confused);
    int count = 0;
    for (const detail::Scored& option : confused) {
      out << left(option.content, 15) << "\t " << fixed_left(option.value, 7, 5) << "\t ";
      if (++count % 4 == 0) {
        out << '\n' << left("", width) << " \t" << right("", 6) << " \t";
      }
    }
    out << '\n';
  }
}

}  // namespace

int parg_dependencies(std::span<const std::string> args, std::ostream& out, std::ostream& err) {
  Arguments a = Arguments::parse(args, out, err);
  if (a.invalid) {
    return 1;
  }
  EdgeType type = EdgeType::PARG;
  std::vector<Graph> gold;
  if (names_json(a.gold_file)) {
    gold = gold_json_graphs(a.gold_file);
    type = EdgeType::CANDC;
  } else {
    gold = parg_graphs(a.gold_file);
  }
  std::vector<std::vector<Graph>> system;
  if (names_json(a.syst_file)) {
    system = system_json_graphs(a.syst_file);
  } else {
    for (Graph& graph : parg_graphs(a.syst_file)) {  // the first parse only
      system.push_back({std::move(graph)});
    }
  }
  if (gold.size() != system.size()) {
    out << "File sizes don't match:\tG:" << gold.size() << "\tS:" << system.size() << '\n';
    return 0;
  }
  double covered = 0;
  for (std::size_t i = 0; i < system.size(); ++i) {
    covered += system[i][0].edges.empty() && !gold[i].edges.empty() ? 0 : 1;
  }
  out << "Coverage: " << util::java_double_to_string(100 * covered / static_cast<double>(gold.size())) << '\n';
  out << "Gold: " << left(a.gold_file, 30) << '\n';
  out << "Syst: " << left(a.syst_file, 30) << '\n';
  out << "-------------------------------------------------------\n";
  if (a.mode == EvalMode::All) {
    a.verbose = false;  // this would print far too much
    for (const EvalMode mode : {EvalMode::Undirected, EvalMode::Directed, EvalMode::Argument, EvalMode::NoFeatures,
                                EvalMode::SimplifiedDCL, EvalMode::Simplified, EvalMode::Labeled}) {
      evaluate(gold, system, mode, type, a, out, err);
    }
  } else {
    evaluate(gold, system, a.mode, type, a, out, err);
  }
  return 0;
}

int conll_dependencies(std::span<const std::string> args, std::ostream& out, std::ostream& err) {
  Arguments a = Arguments::parse(args, out, err);
  if (a.invalid) {
    return 1;
  }
  std::vector<Graph> gold = conll_gold_graphs(a.gold_file, a.max_length, out);
  const std::vector<std::vector<Graph>> system = conll_system_graphs(a.syst_file, a.max_length, out);
  switch (a.mode) {
    case EvalMode::Undirected:
    case EvalMode::Directed:
      evaluate(gold, system, a.mode, EdgeType::CONLL, a, out, err);
      break;
    case EvalMode::All:
      a.verbose = false;
      a.verbose_length = false;
      evaluate(gold, system, EvalMode::Undirected, EdgeType::CONLL, a, out, err);
      evaluate(gold, system, EvalMode::Directed, EdgeType::CONLL, a, out, err);
      break;
    default:
      err << "Please choose an evaluation mode: [Undirected, Directed, All]\n";
      break;
  }
  return 0;
}

int supertag_accuracy(std::span<const std::string> args, std::ostream& out, std::ostream& err) {
  const Arguments a = Arguments::parse(args, out, err);
  if (a.invalid) {
    return 1;
  }
  out << "Reading: " << a.gold_file << '\n';
  std::vector<Tags> gold = names_json(a.gold_file) ? gold_json_tags(a.gold_file) : gold_auto_tags(a.gold_file, a);
  out << "Reading: " << a.syst_file << '\n';
  std::vector<int> lengths;
  std::vector<std::vector<Tags>> system =
      names_json(a.syst_file) ? system_json_tags(a.syst_file, a, lengths) : system_auto_tags(a.syst_file);

  if (!lengths.empty()) {  // only sentences up to the longest allowed
    std::vector<Tags> short_gold;
    std::vector<std::vector<Tags>> short_system;
    for (std::size_t i = 0; i < lengths.size(); ++i) {
      if (lengths[i] <= a.max_length) {
        short_gold.push_back(gold.at(i));
        short_system.push_back(system.at(i));
      }
    }
    gold = std::move(short_gold);
    system = std::move(short_system);
  }
  if (system.size() != gold.size()) {
    out << "Files have different number of sentences: S:" << system.size() << "\t G:" << gold.size() << '\n';
    out << "Exiting\n";
    return 0;
  }

  JavaMap<int> gold_counts;
  JavaMap<int> counts;
  JavaMap<int> correct_counts;
  JavaMap<int> oracle_counts;
  JavaMap<int> oracle_correct_counts;
  Confusion predicted_to_gold;
  Confusion oracle_predicted_to_gold;
  const bool details = a.verbose || a.confusion;
  int correct = 0;
  int oracle_correct = 0;
  int total = 0;
  for (std::size_t i = 0; i < gold.size(); ++i) {
    const Tags& gold_tags = gold[i];
    if (system[i].empty()) {
      throw EvaluationError("A sentence of the system has no parse at all");
    }
    const Tags& first = system[i][0];
    correct += matches(gold_tags, first, out);
    total += static_cast<int>(gold_tags.size());
    if (details) {
      add_counts(&first, gold_tags, correct_counts, a.confusion ? &predicted_to_gold : nullptr);
      add_counts(&gold_tags, gold_counts);
      add_counts(&first, counts);
    }
    if (a.oracle) {
      const Tags* best = nullptr;
      int best_score = 0;
      for (const Tags& prediction : system[i]) {
        const int score = matches(gold_tags, prediction, out);
        if (score > best_score) {
          best_score = score;
          best = &prediction;
        }
      }
      oracle_correct += best_score;
      if (details) {
        add_counts(best, gold_tags, oracle_correct_counts, a.confusion ? &oracle_predicted_to_gold : nullptr);
        add_counts(best, oracle_counts);
      }
    }
  }

  out << "Sentences: " << right(std::to_string(gold.size()), 6) << "  Correct   Total  Accuracy\n";
  out << "SuperTag Accuracy: " << right(std::to_string(correct), 6) << "   " << right(std::to_string(total), 6) << "   "
      << fixed_right(detail::precision(correct, total), 5, 2) << '\n';
  if (a.oracle) {
    out << "SuperTag Oracle  : " << right(std::to_string(oracle_correct), 6) << "   " << right(std::to_string(total), 6)
        << "   " << fixed_right(detail::precision(oracle_correct, total), 5, 2) << '\n';
  }

  std::vector<detail::Scored> vals;
  if (details) {
    for (const std::string& tag : gold_counts.keys()) {
      vals.push_back({tag, static_cast<double>(gold_counts.get(tag))});
    }
    detail::sort_scored(vals);
  }
  if (a.verbose) {
    out << '\n' << left("Category", 25) << "    " << right("Count", 5) << "            " << right("Viterbi", 8);
    out << (a.oracle ? "                   Oracle\n" : "\n");
    out << "------------------------------------------------------------\n";
    const auto row = [&](const JavaMap<int>& right_counts, const JavaMap<int>& all, const std::string& tag) {
      const int hit = right_counts.get(tag);
      out << fixed_right(detail::precision(hit, all.get(tag)), 6, 2) << "   "
          << fixed_right(detail::precision(hit, gold_counts.get(tag)), 6, 2) << "   "
          << fixed_right(detail::harmonic_mean(hit, all.get(tag), gold_counts.get(tag)), 6, 2);
    };
    for (const detail::Scored& pair : vals) {
      out << left(pair.content, 25) << "   " << right(std::to_string(static_cast<int>(pair.value)), 6) << "   ";
      row(correct_counts, counts, pair.content);
      if (a.oracle) {
        out << "  |  ";
        row(oracle_correct_counts, oracle_counts, pair.content);
      }
      out << '\n';
    }
  }
  if (a.confusion) {
    out << "---------------------- Viterbi Confusion ---------------------------------\n";
    print_confusion(predicted_to_gold, vals, out, err);
    if (a.oracle) {
      out << "---------------------- Oracle Confusion ---------------------------------\n";
      print_confusion(oracle_predicted_to_gold, vals, out, err);
    }
  }
  return 0;
}

// ------------------------------------------------------------ induced tags

namespace {

using Key = std::optional<std::string>;  // Java counts a missing value as a key of its own

double entropy(const std::map<Key, int>& counts, int total) {
  double entropy = 0;
  for (const auto& [id, count] : counts) {
    const double p = 1.0 * count / total;
    if (p != 0.0) {
      entropy -= p * std::log(p) / std::log(2);
    }
  }
  return entropy;
}

// Many-to-one accuracy and V-measure of the clusters against one kind of tag.
void evaluate_tags(const std::vector<JsonSentence>& sentences, std::string_view type,
                   std::optional<std::string> data::JsonWord::* tag_of, bool ignore_punct, std::ostream& out) {
  std::map<Key, std::map<Key, int>> votes;
  std::map<Key, int> cluster_totals;
  std::map<Key, int> tag_totals;
  int counts = 0;
  for (const JsonSentence& json : sentences) {
    if (!json.words) {
      continue;
    }
    for (const data::JsonWord& word : *json.words) {
      if (ignore_punct && word.upos == Key(".")) {
        continue;
      }
      const Key& tag = word.*tag_of;
      if (!tag) {
        out << left(type, 5) << " M-1: N/A\tVM: N/A\n";
        return;
      }
      ++counts;
      votes[word.cluster][tag] += 1;
      cluster_totals[word.cluster] += 1;
      tag_totals[tag] += 1;
    }
  }
  double many_to_one = 0;
  for (const auto& [cluster, tags] : votes) {
    int most = 0;
    for (const auto& [tag, count] : tags) {
      most = std::max(most, count);
    }
    many_to_one += most;
  }
  const double cluster_entropy = entropy(cluster_totals, counts);
  const double tag_entropy = entropy(tag_totals, counts);
  double mutual_information = 0;
  for (const auto& [cluster, cluster_count] : cluster_totals) {
    const double p_cluster = 1.0 * cluster_count / counts;
    for (const auto& [tag, tag_count] : tag_totals) {
      const double p_tag = 1.0 * tag_count / counts;
      const auto both = votes[cluster].find(tag);
      const double p_both = both == votes[cluster].end() ? 0.0 : 1.0 * both->second / counts;
      if (p_both != 0.0) {
        mutual_information += p_both * std::log(p_both / (p_tag * p_cluster)) / std::log(2);
      }
    }
  }
  // Completeness and homogeneity from the conditional entropies.
  const double c = 1 - ((cluster_entropy - mutual_information) / cluster_entropy);
  const double h = 1 - ((tag_entropy - mutual_information) / tag_entropy);
  out << left(type, 5) << " M-1: " << fixed_left(100.0 * many_to_one / counts, 7, 2) << "\tVM: "
      << fixed_left(100.0 * 2 * h * c / (h + c), 7, 2) << '\n';
}

}  // namespace

int tag_evaluator(std::span<const std::string> args, std::ostream& out, std::ostream& err) {
  const Arguments a = Arguments::parse(args, out, err);
  if (a.invalid) {
    return 1;
  }
  const std::vector<JsonSentence> sentences = JsonSentence::read_json(a.syst_file);
  evaluate_tags(sentences, "UPOS", &data::JsonWord::upos, a.remove_punct, out);
  evaluate_tags(sentences, "POS", &data::JsonWord::pos, a.remove_punct, out);
  evaluate_tags(sentences, "CPOS", &data::JsonWord::cpos, a.remove_punct, out);
  return 0;
}

}  // namespace ccgi::evaluation
