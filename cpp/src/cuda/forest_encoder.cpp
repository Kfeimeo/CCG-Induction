#include <algorithm>
#include <bit>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "ccgi/cuda/forest_batch.hpp"
#include "ccgi/math/log.hpp"

namespace ccgi::cuda {

namespace lg = math::log;
using parser::BackPointer;
using parser::Chart;
using parser::ChartItem;

namespace {

constexpr std::size_t z(int i) noexcept { return static_cast<std::size_t>(i); }
int n(std::size_t size) {
  if (size > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::length_error("Forest batch too large: lower cudaBatchSentences");
  }
  return static_cast<int>(size);
}

// An edge type: how its weight is computed and what it counts.
struct TypeKey {
  std::uint64_t fixed = 0;  // the bits of the weight
  std::array<int, 5> parameters{-1, -1, -1, -1, -1};
  std::vector<int> slots;
  friend auto operator<=>(const TypeKey&, const TypeKey&) = default;
};

constexpr std::uint64_t mix(std::uint64_t hash, std::uint64_t value) noexcept {
  hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
  return hash;
}

struct KeyHash {
  std::size_t operator()(const Slot& slot) const noexcept {
    std::uint64_t hash = static_cast<std::uint64_t>(slot.distribution) * 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < slot.pair.size; ++i) {
      hash = mix(hash, static_cast<std::uint64_t>(slot.pair.cond[z(i)]));
    }
    return static_cast<std::size_t>(mix(hash, static_cast<std::uint64_t>(slot.pair.outcome)));
  }
  std::size_t operator()(const TypeKey& key) const noexcept {
    std::uint64_t hash = key.fixed;
    for (const int parameter : key.parameters) {
      hash = mix(hash, static_cast<std::uint64_t>(parameter));
    }
    for (const int slot : key.slots) {
      hash = mix(hash, static_cast<std::uint64_t>(slot));
    }
    return static_cast<std::size_t>(hash);
  }
};

// Numbers keys in the order they are first seen.
template <typename Key>
class Interner {
 public:
  int intern(const Key& key) {
    const auto [known, fresh] = ids_.try_emplace(key, n(keys_.size()));
    if (fresh) {
      keys_.push_back(key);
    }
    return known->second;
  }
  [[nodiscard]] const std::vector<Key>& keys() const noexcept { return keys_; }

 private:
  std::unordered_map<Key, int, KeyHash> ids_;
  std::vector<Key> keys_;
};

// Notes what the model counts for an edge instead of counting it.
class Recorder final : public learning::CountsArray {
 public:
  std::vector<std::pair<const learning::Distribution*, learning::Pair>> steps;
  void add(learning::Distribution& distribution, const learning::Pair& pair, double /*value*/) override {
    steps.emplace_back(&distribution, pair);
  }
};

// The distributions of a model: a handful, searched in order.
using DistributionIndex = std::vector<const learning::Distribution*>;

// What one thread has seen so far.
struct Worker {
  Interner<Slot> parameters;
  Interner<Slot> slots;
  Interner<TypeKey> types;
  Recorder recorder;
};

// The forest of a sentence. Its nodes are numbered with the internal ones
// first; types are those of the worker.
struct EncodedChart {
  bool has_parse = false;
  int worker = 0;
  int nodes = 0;
  int internal_nodes = 0;
  int edges = 0;
  int root = 0;
  std::vector<int> bottom_level;
  std::vector<int> top_level;
  std::vector<int> out_offset;
  std::vector<int> edge_left;
  std::vector<int> edge_right;
  std::vector<int> edge_type;
};

int index_of(const DistributionIndex& index, const learning::Distribution* distribution) {
  for (std::size_t i = 0; i < index.size(); ++i) {
    if (index[i] == distribution) {
      return static_cast<int>(i);
    }
  }
  throw std::logic_error("Distribution not registered with the model: " + distribution->identifier);
}

EncodedChart encode_chart(const Chart& chart, models::ArgumentModel& model, const DistributionIndex& index,
                          Worker& worker, int worker_id) {
  EncodedChart ec;
  if (!chart.success()) {
    return ec;
  }

  // Depth first from the root; an item is finished after its children.
  std::unordered_map<const ChartItem*, int> ids;
  std::vector<const ChartItem*> items;
  std::vector<char> finished;
  std::vector<int> post_order;
  std::vector<std::pair<int, std::size_t>> stack;  // item, next step: two per way of building it
  // The children of every step, as items: by item where its steps start,
  // then left and right of each (-1: none).
  std::vector<std::size_t> steps_of;
  std::vector<int> child;
  const auto add = [&](const ChartItem* item) {
    items.push_back(item);
    finished.push_back(0);
    steps_of.push_back(child.size());
    child.resize(child.size() + 2 * item->children.size(), -1);
  };
  ids.emplace(chart.top, 0);
  add(chart.top);
  stack.emplace_back(0, 0);
  while (!stack.empty()) {
    const int u = stack.back().first;
    const std::size_t step = stack.back().second;
    const ChartItem& item = *items[z(u)];
    if (step / 2 >= item.children.size()) {
      finished[z(u)] = 1;
      post_order.push_back(u);
      stack.pop_back();
      continue;
    }
    stack.back().second = step + 1;
    const BackPointer& bp = item.children[step / 2];
    const ChartItem* below = step % 2 == 0 ? bp.left : bp.right;
    if (below == nullptr) {
      continue;
    }
    const auto [known, fresh] = ids.try_emplace(below, n(items.size()));
    child[steps_of[z(u)] + step] = known->second;
    if (fresh) {
      add(below);
      stack.emplace_back(known->second, 0);
    } else if (finished[z(known->second)] == 0) {
      throw std::logic_error("Cycle in a parse forest");
    }
  }
  const auto left_of = [&](int u, std::size_t step) { return child[steps_of[z(u)] + 2 * step]; };
  const auto right_of = [&](int u, std::size_t step) { return child[steps_of[z(u)] + 2 * step + 1]; };
  const int nodes = n(items.size());

  // Height above the words, and the longest way down from the root.
  std::vector<int> bottom(z(nodes), 0);
  int internal = 0;
  int edges = 0;
  for (const int u : post_order) {
    const ChartItem& item = *items[z(u)];
    if (item.children.empty()) {
      continue;
    }
    internal += 1;
    edges += n(item.children.size());
    int below = 0;
    for (std::size_t step = 0; step < item.children.size(); ++step) {
      below = std::max(below, bottom[z(left_of(u, step))]);
      if (right_of(u, step) >= 0) {
        below = std::max(below, bottom[z(right_of(u, step))]);
      }
    }
    bottom[z(u)] = below + 1;
  }
  std::vector<int> top(z(nodes), -1);
  top[0] = 0;
  for (auto u = post_order.rbegin(); u != post_order.rend(); ++u) {
    const int depth = top[z(*u)];
    for (std::size_t step = 0; step < items[z(*u)]->children.size(); ++step) {
      int& left = top[z(left_of(*u, step))];
      left = std::max(left, depth + 1);
      if (right_of(*u, step) >= 0) {
        int& right = top[z(right_of(*u, step))];
        right = std::max(right, depth + 1);
      }
    }
  }

  std::vector<int> local(z(nodes));
  std::vector<int> local_items(z(nodes));
  int next_internal = 0;
  int next_leaf = internal;
  for (int u = 0; u < nodes; ++u) {
    const int id = items[z(u)]->children.empty() ? next_leaf++ : next_internal++;
    local[z(u)] = id;
    local_items[z(id)] = u;
  }

  ec.has_parse = true;
  ec.worker = worker_id;
  ec.nodes = nodes;
  ec.internal_nodes = internal;
  ec.edges = edges;
  ec.root = local[0];
  ec.bottom_level.resize(z(nodes));
  ec.top_level.resize(z(nodes));
  for (int u = 0; u < nodes; ++u) {
    ec.bottom_level[z(local[z(u)])] = bottom[z(u)];
    ec.top_level[z(local[z(u)])] = top[z(u)];
  }
  ec.out_offset.reserve(z(internal) + 1);
  ec.edge_left.reserve(z(edges));
  ec.edge_right.reserve(z(edges));
  ec.edge_type.reserve(z(edges));

  TypeKey key;
  for (int u = 0; u < internal; ++u) {
    ec.out_offset.push_back(n(ec.edge_left.size()));
    const int item = local_items[z(u)];
    const ChartItem& parent = *items[z(item)];
    for (std::size_t step = 0; step < parent.children.size(); ++step) {
      const BackPointer& bp = parent.children[step];
      ec.edge_left.push_back(local[z(left_of(item, step))]);
      ec.edge_right.push_back(right_of(item, step) >= 0 ? local[z(right_of(item, step))] : -1);

      const models::ArgumentModel::Factors factors = model.factors(chart, parent, bp);
      key.fixed = std::bit_cast<std::uint64_t>(factors.fixed + 0.0);
      key.parameters.fill(-1);
      for (int i = 0; i < factors.size; ++i) {
        const auto& [distribution, pair] = factors.terms[z(i)];
        key.parameters[z(i)] = worker.parameters.intern({index_of(index, distribution), pair});
      }
      worker.recorder.steps.clear();
      model.count(chart, parent, bp, lg::kOne, worker.recorder);
      key.slots.clear();
      for (const auto& [distribution, pair] : worker.recorder.steps) {
        key.slots.push_back(worker.slots.intern({index_of(index, distribution), pair}));
      }
      ec.edge_type.push_back(worker.types.intern(key));
    }
  }
  ec.out_offset.push_back(n(ec.edge_left.size()));
  return ec;
}

// Numbers what `used` refers to by first use; -1 stays.
class Renumbering {
 public:
  explicit Renumbering(std::size_t size) : new_id_(size, -1) {}
  int operator()(int old) {
    if (old < 0) {
      return old;
    }
    int& id = new_id_[z(old)];
    if (id < 0) {
      id = n(order_.size());
      order_.push_back(old);
    }
    return id;
  }
  /// Old ids in their new order.
  [[nodiscard]] const std::vector<int>& order() const noexcept { return order_; }

 private:
  std::vector<int> new_id_;
  std::vector<int> order_;
};

ForestBatch build(std::vector<EncodedChart>& charts, const std::vector<Worker>& workers) {
  ForestBatch batch;
  ForestTopology& t = batch.topology;
  t.sentences = n(charts.size());

  long long all_nodes = 0;
  long long all_edges = 0;
  for (const EncodedChart& ec : charts) {
    if (!ec.has_parse) {
      continue;
    }
    all_nodes += ec.nodes;
    all_edges += ec.edges;
    t.internal_nodes += ec.internal_nodes;
    for (int u = 0; u < ec.internal_nodes; ++u) {
      t.max_bottom_level = std::max(t.max_bottom_level, ec.bottom_level[z(u)]);
      t.max_top_level = std::max(t.max_top_level, ec.top_level[z(u)]);
    }
  }
  if (all_nodes > std::numeric_limits<int>::max() || 2 * all_edges > std::numeric_limits<int>::max()) {
    throw std::length_error("Forest batch too large: lower cudaBatchSentences");
  }
  t.nodes = static_cast<int>(all_nodes);
  t.edges = static_cast<int>(all_edges);

  // What the threads have seen, without the duplicates.
  Interner<Slot> parameters;
  Interner<Slot> slots;
  Interner<TypeKey> types;
  std::vector<std::vector<int>> worker_types(workers.size());
  for (std::size_t w = 0; w < workers.size(); ++w) {
    const std::vector<Slot>& worker_parameters = workers[w].parameters.keys();
    const std::vector<Slot>& worker_slots = workers[w].slots.keys();
    std::vector<int> parameter_ids;
    std::vector<int> slot_ids;
    parameter_ids.reserve(worker_parameters.size());
    slot_ids.reserve(worker_slots.size());
    for (const Slot& slot : worker_parameters) {
      parameter_ids.push_back(parameters.intern(slot));
    }
    for (const Slot& slot : worker_slots) {
      slot_ids.push_back(slots.intern(slot));
    }
    for (const TypeKey& key : workers[w].types.keys()) {
      TypeKey global = key;
      for (int& parameter : global.parameters) {
        parameter = parameter >= 0 ? parameter_ids[z(parameter)] : -1;
      }
      for (int& slot : global.slots) {
        slot = slot_ids[z(slot)];
      }
      worker_types[w].push_back(types.intern(global));
    }
  }

  // Internal nodes by bottom level, within a level by sentence.
  std::vector<int> bottom_count(z(t.max_bottom_level) + 1, 0);
  for (const EncodedChart& ec : charts) {
    for (int u = 0; ec.has_parse && u < ec.internal_nodes; ++u) {
      bottom_count[z(ec.bottom_level[z(u)])] += 1;
    }
  }
  t.bottom_level_start.resize(bottom_count.size());
  t.bottom_level_end.resize(bottom_count.size());
  std::vector<int> bottom_cursor(bottom_count.size());
  int offset = 0;
  for (std::size_t level = 0; level < bottom_count.size(); ++level) {
    t.bottom_level_start[level] = bottom_cursor[level] = offset;
    offset += bottom_count[level];
    t.bottom_level_end[level] = offset;
  }

  std::vector<std::vector<int>> global_of(charts.size());
  t.sent_root_node.assign(charts.size(), -1);
  std::vector<int> top_count(z(t.max_top_level) + 1, 0);
  int next_leaf = t.internal_nodes;
  for (std::size_t s = 0; s < charts.size(); ++s) {
    const EncodedChart& ec = charts[s];
    if (!ec.has_parse) {
      continue;
    }
    std::vector<int>& map = global_of[s];
    map.resize(z(ec.nodes));
    for (int u = 0; u < ec.internal_nodes; ++u) {
      map[z(u)] = bottom_cursor[z(ec.bottom_level[z(u)])]++;
      top_count[z(ec.top_level[z(u)])] += 1;
    }
    for (int u = ec.internal_nodes; u < ec.nodes; ++u) {
      map[z(u)] = next_leaf++;
    }
    t.sent_root_node[s] = map[z(ec.root)];
  }

  t.top_level_start.resize(top_count.size());
  t.top_level_end.resize(top_count.size());
  std::vector<int> top_cursor(top_count.size());
  offset = 0;
  for (std::size_t depth = 0; depth < top_count.size(); ++depth) {
    t.top_level_start[depth] = top_cursor[depth] = offset;
    offset += top_count[depth];
    t.top_level_end[depth] = offset;
  }
  t.top_order_nodes.resize(z(t.internal_nodes));
  std::vector<int> sentence_of(z(t.internal_nodes));
  std::vector<int> local_of(z(t.internal_nodes));
  for (std::size_t s = 0; s < charts.size(); ++s) {
    const EncodedChart& ec = charts[s];
    for (int u = 0; ec.has_parse && u < ec.internal_nodes; ++u) {
      const int node = global_of[s][z(u)];
      t.top_order_nodes[z(top_cursor[z(ec.top_level[z(u)])]++)] = node;
      sentence_of[z(node)] = n(s);
      local_of[z(node)] = u;
    }
  }

  // Edges by parent. Types, parameters and count slots are numbered by
  // first use, which makes the batch the same for any number of threads.
  Renumbering type_ids(types.keys().size());
  t.out_edge_offset.reserve(z(t.internal_nodes) + 1);
  t.edge_parent.reserve(z(t.edges));
  t.edge_left.reserve(z(t.edges));
  t.edge_right.reserve(z(t.edges));
  t.edge_sent.reserve(z(t.edges));
  t.edge_type.reserve(z(t.edges));
  std::vector<int> in_degree(z(t.internal_nodes), 0);
  for (int node = 0; node < t.internal_nodes; ++node) {
    t.out_edge_offset.push_back(n(t.edge_parent.size()));
    const int s = sentence_of[z(node)];
    const int u = local_of[z(node)];
    const EncodedChart& ec = charts[z(s)];
    const std::vector<int>& map = global_of[z(s)];
    for (int e = ec.out_offset[z(u)]; e < ec.out_offset[z(u) + 1]; ++e) {
      const int left = map[z(ec.edge_left[z(e)])];
      const int right = ec.edge_right[z(e)] >= 0 ? map[z(ec.edge_right[z(e)])] : -1;
      t.edge_parent.push_back(node);
      t.edge_left.push_back(left);
      t.edge_right.push_back(right);
      t.edge_sent.push_back(s);
      t.edge_type.push_back(type_ids(worker_types[z(ec.worker)][z(ec.edge_type[z(e)])]));
      if (left < t.internal_nodes) {
        in_degree[z(left)] += 1;
      }
      if (right >= 0 && right < t.internal_nodes) {
        in_degree[z(right)] += 1;
      }
    }
  }
  t.out_edge_offset.push_back(n(t.edge_parent.size()));
  charts.clear();

  // The same edges by child.
  t.in_edge_offset.reserve(z(t.internal_nodes) + 1);
  offset = 0;
  for (const int degree : in_degree) {
    t.in_edge_offset.push_back(offset);
    offset += degree;
  }
  t.in_edge_offset.push_back(offset);
  t.in_edges = offset;
  std::vector<int> in_cursor(t.in_edge_offset.begin(), t.in_edge_offset.end() - 1);
  t.in_parent.resize(z(t.in_edges));
  t.in_sibling.resize(z(t.in_edges));
  t.in_edge_id.resize(z(t.in_edges));
  for (int e = 0; e < t.edges; ++e) {
    const int left = t.edge_left[z(e)];
    const int right = t.edge_right[z(e)];
    if (left < t.internal_nodes) {
      const int k = in_cursor[z(left)]++;
      t.in_parent[z(k)] = t.edge_parent[z(e)];
      t.in_sibling[z(k)] = right;
      t.in_edge_id[z(k)] = e;
    }
    if (right >= 0 && right < t.internal_nodes) {
      const int k = in_cursor[z(right)]++;
      t.in_parent[z(k)] = t.edge_parent[z(e)];
      t.in_sibling[z(k)] = left;
      t.in_edge_id[z(k)] = e;
    }
  }

  // The tables of the edge types.
  t.edge_types = n(type_ids.order().size());
  Renumbering parameter_ids(parameters.keys().size());
  Renumbering slot_ids(slots.keys().size());
  batch.type_fixed_weight.reserve(z(t.edge_types));
  batch.type_parameters.reserve(z(t.edge_types));
  batch.type_count_offset.reserve(z(t.edge_types) + 1);
  for (const int old : type_ids.order()) {
    const TypeKey& key = types.keys()[z(old)];
    batch.type_fixed_weight.push_back(std::bit_cast<double>(key.fixed));
    std::array<int, 5> type_parameters{};
    for (std::size_t i = 0; i < type_parameters.size(); ++i) {
      type_parameters[i] = parameter_ids(key.parameters[i]);
    }
    batch.type_parameters.push_back(type_parameters);
    batch.type_count_offset.push_back(n(batch.type_count_slots.size()));
    for (const int slot : key.slots) {
      batch.type_count_slots.push_back(slot_ids(slot));
    }
  }
  batch.type_count_offset.push_back(n(batch.type_count_slots.size()));
  for (const int old : parameter_ids.order()) {
    batch.parameters.push_back(parameters.keys()[z(old)]);
  }
  for (const int old : slot_ids.order()) {
    batch.count_slots.push_back(slots.keys()[z(old)]);
  }
  return batch;
}

}  // namespace

long long ForestTopology::device_bytes() const noexcept {
  return 4LL * sentences + 12LL * (internal_nodes + 1LL) + 20LL * edges + 12LL * in_edges;
}

void ForestTopology::release_arrays() {
  for (std::vector<int>* array :
       {&bottom_level_start, &bottom_level_end, &out_edge_offset, &edge_parent, &edge_left, &edge_right, &edge_sent,
        &edge_type, &top_level_start, &top_level_end, &top_order_nodes, &in_edge_offset, &in_parent, &in_sibling,
        &in_edge_id}) {
    std::vector<int>().swap(*array);
  }
}

void ForestBatch::type_weights(const models::Model& model, std::vector<double>& weights) const {
  std::vector<double> values;
  values.reserve(parameters.size());
  for (const Slot& slot : parameters) {
    values.push_back(model.distributions()[z(slot.distribution)]->p(slot.pair));
  }
  weights.resize(type_fixed_weight.size());
  for (std::size_t type = 0; type < weights.size(); ++type) {
    double weight = type_fixed_weight[type];
    for (const int parameter : type_parameters[type]) {
      if (parameter >= 0) {
        weight = lg::mul(weight, values[z(parameter)]);
      }
    }
    weights[type] = weight;
  }
}

void ForestBatch::add_counts(const models::Model& model, const std::vector<double>& type_log_counts,
                             learning::CountsArray& counts) const {
  std::vector<double> sums(count_slots.size(), lg::kZero);
  for (std::size_t type = 0; type < type_fixed_weight.size(); ++type) {
    const double count = type_log_counts[type];
    if (count == lg::kZero) {
      continue;
    }
    for (int k = type_count_offset[type]; k < type_count_offset[type + 1]; ++k) {
      double& sum = sums[z(type_count_slots[z(k)])];
      sum = lg::add(sum, count);
    }
  }
  for (std::size_t slot = 0; slot < sums.size(); ++slot) {
    if (sums[slot] != lg::kZero) {
      counts.add(*model.distributions()[z(count_slots[slot].distribution)], count_slots[slot].pair, sums[slot]);
    }
  }
}

ForestBatch encode(const parser::Charts& charts, std::size_t begin, std::size_t end, models::ArgumentModel& model,
                   util::ThreadPool& pool) {
  const DistributionIndex index(model.distributions().begin(), model.distributions().end());
  std::vector<Worker> workers(z(pool.size()));
  std::vector<EncodedChart> encoded(end - begin);
  pool.run(encoded.size(), [&](std::size_t i, int worker) {
    encoded[i] = encode_chart(*charts[begin + i], model, index, workers[z(worker)], worker);
  });
  return build(encoded, workers);
}

}  // namespace ccgi::cuda
