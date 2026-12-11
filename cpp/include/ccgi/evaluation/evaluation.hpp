#pragma once

#include <iosfwd>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "ccgi/ccg/atoms.hpp"

// The evaluation programs of the Java version (package evaluation): the
// dependencies, supertags and induced tags of a system against a gold
// standard. Their reports go to a stream, line for line as Java prints them.
namespace ccgi::evaluation {

/// Thrown where the Java programs end with an exception: files that do not
/// fit together, categories that cannot be read.
class EvaluationError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

/// When an edge of the system (x, y, category, argument) counts as an edge
/// of the gold standard (a, b, category, argument).
enum class EvalMode {
  Undirected,     // x = a and y = b, or the other way round
  Directed,       // x = a and y = b
  Argument,       // and the same kind of argument
  Labeled,        // and the same category and argument
  NoFeatures,     // and the same category without features and argument
  Simplified,     // ... and with S\N read as S
  SimplifiedDCL,  // ... where a declarative keeps its subject
  All,            // every comparison above
};
[[nodiscard]] std::string_view to_string(EvalMode mode);

enum class EdgeType { PARG, CANDC, CONLL };

/// The command line of an evaluation program: gold=FILE system=FILE and
/// -v -vl -vdl -o -m=MODE -l=LENGTH -systFeats -confusion -removePunct.
struct Arguments {
  std::string gold_file;
  std::string syst_file;
  bool verbose = false;
  bool verbose_length = false;
  bool verbose_dep_length = false;
  bool oracle = false;
  bool invalid = true;
  bool confusion = false;
  bool system_has_features = false;
  EvalMode mode = EvalMode::All;
  int max_length = std::numeric_limits<int>::max();
  bool remove_punct = false;

  /// Unknown arguments are named on `err`; without a system file the usage
  /// goes to `out` and the arguments stay invalid.
  static Arguments parse(std::span<const std::string> args, std::ostream& out, std::ostream& err);
};

struct Edge {
  int from = 0;
  int to = 0;
  int arg = -1;
  std::string cat;
};

/// The dependencies of one sentence.
class Graph {
 public:
  explicit Graph(int length) : sentence_length(length) {}

  std::vector<Edge> edges;
  int sentence_length;

  /// conj edges of C&C are left out.
  void add_edge(int from, int to, std::string category, int slot, EdgeType type);
  /// A line of a PARG or CoNLL file.
  void add_edge(std::string_view line, EdgeType type);
  /// The edge of this (gold) graph that an edge of the system counts as.
  [[nodiscard]] const Edge* contains(const Edge& other, EvalMode mode, EdgeType type, bool system_has_features,
                                     ccg::Atoms& atoms) const;
  /// The number of edges; `simplified_dcl` leaves out those whose argument
  /// the simplification removes.
  [[nodiscard]] int size(bool simplified_dcl, ccg::Atoms& atoms) const;
};

/// Scores the first graph of every sentence, and with -o the best one, and
/// prints precision, recall and F1 (DependencyEvaluation.evaluate).
void evaluate(std::vector<Graph>& gold, const std::vector<std::vector<Graph>>& system, EvalMode mode, EdgeType type,
              const Arguments& arguments, std::ostream& out, std::ostream& err);

// The programs. They return the exit status: 0, or 1 for unusable arguments.
int parg_dependencies(std::span<const std::string> args, std::ostream& out, std::ostream& err);
int conll_dependencies(std::span<const std::string> args, std::ostream& out, std::ostream& err);
int supertag_accuracy(std::span<const std::string> args, std::ostream& out, std::ostream& err);
int tag_evaluator(std::span<const std::string> args, std::ostream& out, std::ostream& err);

}  // namespace ccgi::evaluation
