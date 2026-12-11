#pragma once
// The parse forests of a run of sentences as flat arrays, ready for the
// level by level inside-outside of a device
// (CCGInduction.learning.cuda.CudaForestEncoder, CudaForestBatch).
//
// Items become nodes and the ways of building them edges. Edges with the
// same probability and the same counts share an edge type: the device is
// given one weight per type and returns one expected count per type.
#include <array>
#include <compare>
#include <cstddef>
#include <vector>

#include "ccgi/learning/distribution.hpp"
#include "ccgi/models/argument_model.hpp"
#include "ccgi/parser/induction_parser.hpp"
#include "ccgi/util/thread_pool.hpp"

namespace ccgi::cuda {

/// What the device keeps. Internal nodes come first, ordered by their height
/// above the words (bottom level); the words follow.
struct ForestTopology {
  int sentences = 0;
  int nodes = 0;
  int internal_nodes = 0;
  int edges = 0;
  int in_edges = 0;
  int max_bottom_level = 0;
  int max_top_level = 0;
  int edge_types = 0;

  std::vector<int> sent_root_node;      // by sentence; -1 without a parse
  std::vector<int> bottom_level_start;  // by bottom level: a range of nodes
  std::vector<int> bottom_level_end;
  std::vector<int> out_edge_offset;     // by internal node: its edges
  std::vector<int> edge_parent;
  std::vector<int> edge_left;
  std::vector<int> edge_right;          // -1 for unary steps
  std::vector<int> edge_sent;
  std::vector<int> edge_type;
  std::vector<int> top_level_start;     // by depth below the root: a range of top_order_nodes
  std::vector<int> top_level_end;
  std::vector<int> top_order_nodes;
  std::vector<int> in_edge_offset;      // by internal node: the edges it is a child of
  std::vector<int> in_parent;
  std::vector<int> in_sibling;          // -1 for unary steps
  std::vector<int> in_edge_id;

  /// Device memory the arrays take.
  [[nodiscard]] long long device_bytes() const noexcept;
  /// Drops the arrays only the device needs; the sizes and the roots stay.
  void release_arrays();
};

/// An outcome with its context in one of the model's distributions.
struct Slot {
  int distribution = 0;  // index into model.distributions()
  learning::Pair pair;
  friend auto operator<=>(const Slot&, const Slot&) = default;
};

struct ForestBatch {
  ForestTopology topology;

  /// The probabilities the weights are made of.
  std::vector<Slot> parameters;
  /// By edge type: a weight that never changes, and the parameters it is
  /// multiplied with (-1: none).
  std::vector<double> type_fixed_weight;
  std::vector<std::array<int, 5>> type_parameters;

  /// What the expected counts are added to.
  std::vector<Slot> count_slots;
  /// By edge type: a range of type_count_slots, each an index into count_slots.
  std::vector<int> type_count_offset;
  std::vector<int> type_count_slots;

  /// The weights of the edge types under the model's current probabilities.
  void type_weights(const models::Model& model, std::vector<double>& weights) const;
  /// Adds the expected counts of the edge types to the counts of the model.
  void add_counts(const models::Model& model, const std::vector<double>& type_log_counts,
                  learning::CountsArray& counts) const;
};

/// Encodes charts[begin, end). What an edge counts and whether words or
/// tags are generated depends on model.lexicalized and
/// model.lexical_transition: encode again when they change. The result does
/// not depend on the number of threads.
ForestBatch encode(const parser::Charts& charts, std::size_t begin, std::size_t end, models::ArgumentModel& model,
                   util::ThreadPool& pool);

}  // namespace ccgi::cuda
