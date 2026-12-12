#include <cstdlib>
#include <map>
#include <ostream>

#include "ccgi/ccg/category.hpp"
#include "ccgi/evaluation/evaluation.hpp"
#include "../util/java_report.hpp"
#include "detail.hpp"

namespace ccgi::evaluation {

namespace {

using detail::harmonic_mean;
using detail::precision;
using util::report::fixed_right;
using util::report::JavaMap;
using util::report::left;

constexpr const char* kRule = "-------------------------------------------------------";

// The counts of one evaluation (the static fields of DependencyEvaluation).
class Scorer {
 public:
  Scorer(EvalMode mode, EdgeType type, const Arguments& arguments, std::ostream& out, std::ostream& err)
      : mode_(mode),
        type_(type),
        a_(arguments),
        out_(out),
        err_(err),
        // Only where the system predicts labels is there an F1 per label.
        label_f1_(mode == EvalMode::Simplified || mode == EvalMode::SimplifiedDCL || mode == EvalMode::NoFeatures ||
                  mode == EvalMode::Labeled) {}

  void run(std::vector<Graph>& gold, const std::vector<std::vector<Graph>>& system) {
    if (gold.size() > system.size()) {
      throw EvaluationError("The system has fewer sentences than the gold standard");
    }
    const bool dcl = mode_ == EvalMode::SimplifiedDCL;
    const bool gold_dcl = type_ != EdgeType::CONLL && dcl;
    const bool system_dcl = a_.system_has_features && dcl;
    for (std::size_t i = 0; i < gold.size(); ++i) {
      Graph& gold_graph = gold[i];
      const std::vector<Graph>& graphs = system[i];
      if (graphs.empty()) {
        throw EvaluationError("A sentence of the system has no parse at all");
      }
      gold_graph.sentence_length = graphs[0].sentence_length;
      if (gold_graph.size(gold_dcl, atoms_) == 0 || gold_graph.sentence_length > a_.max_length) {
        continue;
      }
      gold_total_ += gold_graph.size(gold_dcl, atoms_);
      add_gold(gold_graph);
      correct_ += score(gold_graph, graphs[0]);
      system_total_ += graphs[0].size(system_dcl, atoms_);
      add_system(graphs[0], gold_graph, viterbi_, system_dcl);

      int best_score = 0;
      const Graph* best = &graphs[0];
      if (gold_graph.edges.size() != best->edges.size() && !best->edges.empty() && type_ == EdgeType::CONLL) {
        err_ << "Dependency numbers don't match: " << i << '\n';
      }
      if (a_.oracle) {
        for (const Graph& graph : graphs) {
          const int value = score(gold_graph, graph);
          if (value > best_score) {
            best_score = value;
            best = &graph;
          }
        }
        oracle_.system_total += best->size(system_dcl, atoms_);
        oracle_correct_ += best_score;
        add_system(*best, gold_graph, oracle_, dcl);
      }
    }
    print_scores();
    print_verbose();
  }

 private:
  // What is counted for the first parse and again for the best one.
  struct Counts {
    JavaMap<int> system_edges;
    JavaMap<int> correct_edges;
    std::map<int, int> correct_by_length;
    std::map<int, int> system_by_length;
    std::map<int, int> correct_by_dep_length;
    std::map<int, int> system_by_dep_length;
    int system_total = 0;  // only used for the oracle
  };

  [[nodiscard]] std::vector<const Edge*> correct_edges(const Graph& gold, const Graph& system) {
    std::vector<const Edge*> found;
    for (const Edge& edge : system.edges) {
      if (const Edge* match = gold.contains(edge, mode_, type_, a_.system_has_features, atoms_)) {
        found.push_back(match);
      }
    }
    return found;
  }

  [[nodiscard]] int score(const Graph& gold, const Graph& system) {
    return static_cast<int>(correct_edges(gold, system).size());
  }

  [[nodiscard]] std::string plain_label(const Edge& edge) const {
    return edge.cat + ' ' + (edge.arg == -1 ? std::string() : std::to_string(edge.arg));
  }

  // Category and argument of an edge as the mode compares them.
  [[nodiscard]] std::string simplified_label(const Edge& edge, bool simplified) {
    if (simplified && mode_ == EvalMode::Simplified) {
      return ccg::drop_arg_no_feats(edge.cat) + ' ' + std::to_string(argument(edge, false));
    }
    if (mode_ == EvalMode::SimplifiedDCL) {
      return ccg::simplify_ccg(edge.cat) + ' ' + std::to_string(argument(edge, true));
    }
    return plain_label(edge);
  }

  [[nodiscard]] int argument(const Edge& edge, bool dcl) {
    if (type_ != EdgeType::PARG) {
      return edge.arg;
    }
    return dcl ? detail::simplify_ccg_argument(edge.cat, edge.arg, atoms_)
               : detail::drop_arg_no_feats_argument(edge.cat, edge.arg, atoms_);
  }

  void add_gold(const Graph& gold) {
    if (a_.verbose) {
      for (const Edge& edge : gold.edges) {
        gold_edges_[simplified_label(edge, true)] += 1;
      }
    }
    if (a_.verbose_length) {
      gold_by_length_[gold.sentence_length] += gold.size(mode_ == EvalMode::SimplifiedDCL, atoms_);
    }
    if (a_.verbose_dep_length) {
      for (const Edge& edge : gold.edges) {
        gold_by_dep_length_[std::abs(edge.from - edge.to)] += 1;
      }
    }
  }

  void add_system(const Graph& system, const Graph& gold, Counts& counts, bool size_dcl) {
    const bool oracle = &counts == &oracle_;
    if (a_.verbose && (!oracle || a_.oracle)) {
      for (const Edge& edge : system.edges) {
        std::string label = simplified_label(edge, a_.system_has_features);
        const Edge* match = gold.contains(edge, mode_, type_, a_.system_has_features, atoms_);
        if (label_f1_) {
          if (match != nullptr) {
            counts.correct_edges[label] += 1;
          }
          counts.system_edges[label] += 1;
        } else {
          if (match != nullptr) {
            label = simplified_label(*match, true);
            counts.correct_edges[label] += 1;
          }
          counts.system_edges[label] += 1;
        }
      }
    }
    if (a_.verbose_length) {
      counts.correct_by_length[system.sentence_length] += score(gold, system);
      counts.system_by_length[system.sentence_length] += system.size(size_dcl, atoms_);
    }
    if (a_.verbose_dep_length) {
      for (const Edge* edge : correct_edges(gold, system)) {
        counts.correct_by_dep_length[std::abs(edge->from - edge->to)] += 1;
      }
      for (const Edge& edge : system.edges) {
        counts.system_by_dep_length[std::abs(edge.from - edge.to)] += 1;
      }
    }
  }

  void print_scores() {
    out_ << left(to_string(mode_), 25) << ":\t" << fixed_right(precision(correct_, system_total_), 6, 2) << '\t'
         << fixed_right(precision(correct_, gold_total_), 6, 2) << '\t'
         << fixed_right(harmonic_mean(correct_, gold_total_, system_total_), 6, 2);
    if (a_.oracle) {
      out_ << "\t|\t" << fixed_right(precision(oracle_correct_, oracle_.system_total), 6, 2) << '\t'
           << fixed_right(precision(oracle_correct_, gold_total_), 6, 2) << '\t'
           << fixed_right(harmonic_mean(oracle_correct_, gold_total_, oracle_.system_total), 6, 2);
    }
    out_ << '\n';
  }

  void print_by_length(const std::map<int, int>& gold, const std::map<int, int>& correct,
                       const std::map<int, int>& system, const std::map<int, int>& oracle_correct,
                       const std::map<int, int>& oracle_system) {
    out_ << kRule << '\n';
    const auto get = [](const std::map<int, int>& map, int key) {
      const auto found = map.find(key);
      return found == map.end() ? 0 : found->second;
    };
    int best_correct = 0;  // these add up over the lengths, as in Java
    int best_system = 0;
    for (const auto& [length, gold_total] : gold) {
      if (length < 1) {
        continue;
      }
      const int right = get(correct, length);
      const int predicted = correct.contains(length) ? get(system, length) : 0;
      out_ << left(std::to_string(length), 5) << "\t\t" << fixed_right(precision(right, predicted), 6, 2) << '\t'
           << fixed_right(precision(right, gold_total), 6, 2) << '\t'
           << fixed_right(harmonic_mean(right, predicted, gold_total), 6, 2);
      if (a_.oracle) {
        if (oracle_correct.contains(length)) {
          best_correct += get(oracle_correct, length);
          best_system += get(oracle_system, length);
        }
        out_ << "\t|\t" << fixed_right(precision(best_correct, best_system), 6, 2) << '\t'
             << fixed_right(precision(best_correct, gold_total), 6, 2) << '\t'
             << fixed_right(harmonic_mean(best_correct, best_system, gold_total), 6, 2);
      }
      out_ << '\n';
    }
  }

  void print_verbose() {
    if (a_.verbose) {
      out_ << kRule << '\n';
      std::vector<detail::Scored> labels;
      for (const std::string& label : gold_edges_.keys()) {
        labels.push_back({label, static_cast<double>(gold_edges_.get(label))});
      }
      detail::sort_scored(labels);
      for (const detail::Scored& pair : labels) {
        const std::string& label = pair.content;
        const int gold = static_cast<int>(pair.value);
        out_ << left(label, 25) << "\t\t" << fixed_right(pair.value, 7, 0) << '\t';
        if (label_f1_) {
          out_ << fixed_right(precision(viterbi_.correct_edges.get(label), viterbi_.system_edges.get(label)), 6, 2)
               << '\t' << fixed_right(precision(viterbi_.correct_edges.get(label), gold), 6, 2) << '\t'
               << fixed_right(harmonic_mean(viterbi_.correct_edges.get(label), gold, viterbi_.system_edges.get(label)),
                              6, 2);
        } else {
          out_ << fixed_right(precision(viterbi_.correct_edges.get(label), gold), 6, 2);
        }
        if (a_.oracle) {
          out_ << "\t|\t";
          if (label_f1_) {
            out_ << fixed_right(precision(oracle_.correct_edges.get(label), oracle_.system_edges.get(label)), 6, 2)
                 << '\t' << fixed_right(precision(oracle_.correct_edges.get(label), gold), 6, 2) << '\t'
                 << fixed_right(
                        harmonic_mean(oracle_.correct_edges.get(label), gold, oracle_.system_edges.get(label)), 6, 2);
          } else {
            out_ << fixed_right(precision(oracle_.correct_edges.get(label), gold), 6, 2);
          }
        }
        out_ << '\n';
      }
    }
    if (a_.verbose_length) {
      print_by_length(gold_by_length_, viterbi_.correct_by_length, viterbi_.system_by_length,
                      oracle_.correct_by_length, oracle_.system_by_length);
    }
    if (a_.verbose_dep_length) {
      print_by_length(gold_by_dep_length_, viterbi_.correct_by_dep_length, viterbi_.system_by_dep_length,
                      oracle_.correct_by_dep_length, oracle_.system_by_dep_length);
    }
  }

  EvalMode mode_;
  EdgeType type_;
  const Arguments& a_;
  std::ostream& out_;
  std::ostream& err_;
  bool label_f1_;
  ccg::Atoms atoms_;

  JavaMap<int> gold_edges_;
  std::map<int, int> gold_by_length_;
  std::map<int, int> gold_by_dep_length_;
  Counts viterbi_;
  Counts oracle_;
  int correct_ = 0;
  int oracle_correct_ = 0;
  int system_total_ = 0;
  int gold_total_ = 0;
};

}  // namespace

void evaluate(std::vector<Graph>& gold, const std::vector<std::vector<Graph>>& system, EvalMode mode, EdgeType type,
              const Arguments& arguments, std::ostream& out, std::ostream& err) {
  Scorer(mode, type, arguments, out, err).run(gold, system);
}

}  // namespace ccgi::evaluation
