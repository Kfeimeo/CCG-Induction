#include <optional>
#include <ostream>
#include <utility>

#include "ccgi/ccg/category.hpp"
#include "ccgi/evaluation/evaluation.hpp"
#include "ccgi/util/java_text.hpp"
#include "detail.hpp"

namespace ccgi::evaluation {

namespace {

ccg::Category read(const std::string& category, ccg::Atoms& atoms) {
  std::optional<ccg::Category> parsed = ccg::parse_category(category, atoms);
  if (!parsed) {
    throw EvaluationError("Cannot read the category " + category);
  }
  return *parsed;
}

void replace_all(std::string& text, std::string_view from, std::string_view to) {
  for (std::size_t at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size())) {
    text.replace(at, from.size(), to);
  }
}

// The argument numbers of a category after a simplification that may have
// removed its first argument (CCGCategoryUtilities.simplifyCCG(String, int)).
int simplified_argument(const std::string& category, const std::string& simplified, int argument, ccg::Atoms& atoms) {
  return read(category, atoms).number_of_arguments() == read(simplified, atoms).number_of_arguments() ? argument
                                                                                                    : argument - 1;
}

int simplify_ccg(const std::string& category, int argument, ccg::Atoms& atoms) {
  return detail::simplify_ccg_argument(category, argument, atoms);
}

int drop_arg_no_feats(const std::string& category, int argument, ccg::Atoms& atoms) {
  return detail::drop_arg_no_feats_argument(category, argument, atoms);
}

// Whether both edges fill an argument of the same category, of a modifier
// or of a predicate alike (CCGCategoryUtilities.ArgumentTypesMatch).
bool argument_types_match(int gold_arg, const std::string& gold_category, int system_arg,
                          const std::string& system_category, bool system_has_features, ccg::Atoms& atoms) {
  const std::optional<ccg::Category> gold = ccg::parse_category(ccg::simplify_ccg(gold_category), atoms);
  gold_arg = simplify_ccg(gold_category, gold_arg, atoms);
  if (!gold || gold_arg == 0) {
    return false;
  }
  const std::optional<ccg::Category> system = ccg::parse_category(
      system_has_features ? ccg::simplify_ccg(system_category) : ccg::no_feats(system_category), atoms);
  if (system_has_features) {
    system_arg = simplify_ccg(system_category, system_arg, atoms);
  }
  if (!system || system_arg == 0) {
    return false;
  }
  return gold->argument(gold_arg) == system->argument(system_arg) &&
         gold->argument_is_modifier(gold_arg) == system->argument_is_modifier(system_arg);
}

}  // namespace

int detail::simplify_ccg_argument(const std::string& category, int argument, ccg::Atoms& atoms) {
  return simplified_argument(category, ccg::simplify_ccg(category), argument, atoms);
}

int detail::drop_arg_no_feats_argument(const std::string& category, int argument, ccg::Atoms& atoms) {
  std::string chinese = category;  // the atoms of the Chinese CCGbank
  replace_all(chinese, "M", "N[num]");
  replace_all(chinese, "QP", "NP");
  replace_all(chinese, "LCP", "PP[lcp]");
  return simplified_argument(chinese, ccg::drop_arg_no_feats(chinese), argument, atoms);
}

std::string_view to_string(EvalMode mode) {
  switch (mode) {
    case EvalMode::Undirected: return "Undirected";
    case EvalMode::Directed: return "Directed";
    case EvalMode::Argument: return "Argument";
    case EvalMode::Labeled: return "Labeled";
    case EvalMode::NoFeatures: return "NoFeatures";
    case EvalMode::Simplified: return "Simplified";
    case EvalMode::SimplifiedDCL: return "SimplifiedDCL";
    case EvalMode::All: return "All";
  }
  return "";
}

Arguments Arguments::parse(std::span<const std::string> args, std::ostream& out, std::ostream& err) {
  Arguments a;
  for (const std::string& argument : args) {
    const std::vector<std::string> split = util::java_split(argument, "=");
    const std::string name = split.empty() ? std::string() : split[0];
    const auto value = [&]() -> const std::string& {
      if (split.size() < 2) {
        throw EvaluationError(name + " needs a value: " + name + "=...");
      }
      return split[1];
    };
    if (name == "gold") {
      a.gold_file = value();
    } else if (name == "system") {
      a.syst_file = value();
    } else if (name == "-v") {
      a.verbose = true;
    } else if (name == "-vl") {
      a.verbose_length = true;
    } else if (name == "-vdl") {
      a.verbose_dep_length = true;
    } else if (name == "-o") {
      a.oracle = true;
    } else if (name == "-m") {
      bool known = false;
      for (const EvalMode mode : {EvalMode::Undirected, EvalMode::Directed, EvalMode::Argument, EvalMode::Labeled,
                                  EvalMode::NoFeatures, EvalMode::Simplified, EvalMode::SimplifiedDCL, EvalMode::All}) {
        if (to_string(mode) == value()) {
          a.mode = mode;
          known = true;
        }
      }
      if (!known) {
        throw EvaluationError("No evaluation mode " + value());
      }
    } else if (name == "-l") {
      a.max_length = util::java_parse_int(value());
    } else if (name == "-systFeats") {
      a.system_has_features = true;
    } else if (name == "-confusion") {
      a.confusion = true;
    } else if (name == "-removePunct") {
      a.remove_punct = true;
    } else {
      err << "Ignoring unknown argument: " << name << '\n';
    }
  }
  if (a.syst_file.empty()) {
    out << "java <Evaluation> gold=<gold file>  system=<system file> [-v -o -m=<mode>]\n";
    return a;
  }
  a.invalid = false;
  return a;
}

void Graph::add_edge(int from, int to, std::string category, int slot, EdgeType type) {
  if (type == EdgeType::CANDC && category == "conj") {
    return;
  }
  edges.push_back(Edge{from, to, type == EdgeType::CONLL ? -1 : slot, std::move(category)});
}

void Graph::add_edge(std::string_view line, EdgeType type) {
  const std::vector<std::string> split = util::java_split_whitespace(line);
  const auto field = [&](std::size_t i) -> const std::string& {
    if (i >= split.size()) {
      throw EvaluationError("Too few columns: " + std::string(line));
    }
    return split[i];
  };
  switch (type) {
    case EdgeType::CONLL:
      add_edge(util::java_parse_int(field(0)), util::java_parse_int(field(7)), field(8), -1, type);
      break;
    case EdgeType::PARG:
      add_edge(util::java_parse_int(field(0)), util::java_parse_int(field(1)), field(2), util::java_parse_int(field(3)),
               type);
      break;
    case EdgeType::CANDC: {
      // word_N (category) slot word_M: the numbers count from one
      const auto index = [](const std::string& word) {
        return util::java_parse_int(util::java_split(word, "_").back()) - 1;
      };
      add_edge(index(field(3)), index(field(0)), ccg::clean_semantics_from_category(field(1)),
               util::java_parse_int(field(2)), type);
      break;
    }
  }
}

const Edge* Graph::contains(const Edge& other, EvalMode mode, EdgeType type, bool system_has_features,
                            ccg::Atoms& atoms) const {
  for (const Edge& e : edges) {
    const bool forward = e.from == other.from && e.to == other.to;
    switch (mode) {
      case EvalMode::Undirected:
        if (forward || (e.from == other.to && e.to == other.from)) {
          return &e;
        }
        break;
      case EvalMode::Directed:
        if (forward) {
          return &e;
        }
        break;
      case EvalMode::NoFeatures:
        if (forward && e.arg == other.arg && ccg::no_feats(other.cat) == ccg::no_feats(e.cat)) {
          return &e;
        }
        break;
      case EvalMode::Argument:
        if (forward && e.arg == other.arg &&
            argument_types_match(e.arg, e.cat, other.arg, other.cat, system_has_features, atoms)) {
          return &e;
        }
        break;
      case EvalMode::SimplifiedDCL: {
        std::string system_cat = other.cat;
        int system_arg = other.arg;
        if (system_has_features) {
          system_cat = ccg::simplify_ccg(system_cat);
          system_arg = type == EdgeType::CANDC ? system_arg : simplify_ccg(other.cat, system_arg, atoms);
        }
        if (forward &&
            ((type == EdgeType::PARG && system_arg == simplify_ccg(e.cat, e.arg, atoms)) ||
             (type == EdgeType::CANDC && system_arg == e.arg)) &&
            system_cat == ccg::simplify_ccg(e.cat)) {
          return &e;
        }
        break;
      }
      case EvalMode::Simplified: {
        std::string system_cat = other.cat;
        int system_arg = other.arg;
        if (system_has_features) {
          system_cat = ccg::drop_arg_no_feats(system_cat);
          system_arg = type == EdgeType::CANDC ? system_arg : drop_arg_no_feats(other.cat, system_arg, atoms);
        }
        if (forward &&
            ((type == EdgeType::PARG && system_arg == drop_arg_no_feats(e.cat, e.arg, atoms)) ||
             (type == EdgeType::CANDC && system_arg == e.arg)) &&  // the arguments of C&C are numbered alike
            system_cat == ccg::drop_arg_no_feats(e.cat)) {
          return &e;
        }
        break;
      }
      case EvalMode::Labeled:
        if (forward && e.arg == other.arg && other.cat == e.cat) {
          return &e;
        }
        break;
      case EvalMode::All:
        throw EvaluationError("Invalid Metric: All");
    }
  }
  return nullptr;
}

int Graph::size(bool simplified_dcl, ccg::Atoms& atoms) const {
  if (!simplified_dcl) {
    return static_cast<int>(edges.size());
  }
  int count = 0;
  for (const Edge& edge : edges) {
    count += simplify_ccg(edge.cat, edge.arg, atoms) != 0 ? 1 : 0;
  }
  return count;
}

}  // namespace ccgi::evaluation
