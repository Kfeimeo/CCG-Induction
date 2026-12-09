#include "ccgi/cuda/inside_outside.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "ccgi/math/log.hpp"

namespace ccgi::cuda {

namespace lg = math::log;

namespace {

// Device memory that is left alone (CudaInsideOutside.VRAM_RESERVE_BYTES).
constexpr long long kDeviceReserve = 1200LL * 1024 * 1024;

class Timer {
 public:
  /// Milliseconds since the last call.
  double lap() {
    const auto now = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(now - last_).count();
    last_ = now;
    return ms;
  }

 private:
  std::chrono::steady_clock::time_point last_ = std::chrono::steady_clock::now();
};

struct Chunk {
  std::size_t first_sentence = 0;
  ForestBatch batch;
  std::unique_ptr<DeviceBatch> device;  // null: sent to the device for each pass
};

// The forests as the device takes them, for a model that generates tags or words.
struct Plan {
  bool lexicalized = false;
  bool lexical_transition = false;
  std::vector<Chunk> chunks;
  [[nodiscard]] bool fits(const models::ArgumentModel& model) const noexcept {
    return lexicalized == model.lexicalized && lexical_transition == model.lexical_transition;
  }
};

Plan encode_all(const parser::Charts& charts, models::ArgumentModel& model, util::ThreadPool& pool, Backend& backend,
                Stats& stats) {
  Plan plan;
  plan.lexicalized = model.lexicalized;
  plan.lexical_transition = model.lexical_transition;
  stats.encodings += 1;
  stats.chunks = stats.resident_chunks = 0;
  stats.sentences = stats.nodes = stats.internal_nodes = stats.edges = stats.in_edges = 0;
  const auto size = static_cast<std::size_t>(std::max(1, model.configuration().cuda_batch_sentences));
  Timer timer;
  for (std::size_t first = 0; first < charts.size(); first += size) {
    Chunk chunk;
    chunk.first_sentence = first;
    chunk.batch = encode(charts, first, std::min(charts.size(), first + size), model, pool);
    stats.encode_ms += timer.lap();

    ForestTopology& t = chunk.batch.topology;
    stats.chunks += 1;
    stats.sentences += t.sentences;
    stats.nodes += t.nodes;
    stats.internal_nodes += t.internal_nodes;
    stats.edges += t.edges;
    stats.in_edges += t.in_edges;
    stats.max_bottom_level = std::max(stats.max_bottom_level, t.max_bottom_level);
    stats.max_top_level = std::max(stats.max_top_level, t.max_top_level);
    stats.max_parameters = std::max(stats.max_parameters, static_cast<int>(chunk.batch.parameters.size()));
    stats.max_count_slots = std::max(stats.max_count_slots, static_cast<int>(chunk.batch.count_slots.size()));
    stats.max_edge_types = std::max(stats.max_edge_types, t.edge_types);

    // On the device for good while there is room; otherwise the arrays stay
    // here and are sent for each pass.
    const long long free_bytes = backend.free_memory();
    if (free_bytes < 0 || free_bytes - t.device_bytes() >= kDeviceReserve) {
      chunk.device = backend.upload(t);
      t.release_arrays();
      stats.resident_chunks += 1;
    }
    stats.upload_ms += timer.lap();
    plan.chunks.push_back(std::move(chunk));
  }
  return plan;
}

}  // namespace

struct Session::State {
  std::string backend;  // its description
  const parser::Charts* charts = nullptr;
  std::size_t sentences = 0;
  Stats sizes;  // of the forests
  Plan plan;
};

Session::Session() = default;
Session::~Session() = default;
void Session::reset() { state.reset(); }

namespace {

std::string format(const char* pattern, auto... values) {
  const int length = std::snprintf(nullptr, 0, pattern, values...);
  std::string text(static_cast<std::size_t>(length), '\0');
  std::snprintf(text.data(), text.size() + 1, pattern, values...);
  return text;
}

}  // namespace

std::string Stats::forest_summary() const {
  return format(
      "Forest batches: sents=%lld nodes=%lld internal=%lld edges=%lld inEdges=%lld maxBotLvl=%d maxTopLvl=%d "
      "probParams=%d countSlots=%d edgeTypes=%d chunks=%d (resident=%d) encodings=%d",
      sentences, nodes, internal_nodes, edges, in_edges, max_bottom_level, max_top_level, max_parameters,
      max_count_slots, max_edge_types, chunks, resident_chunks, encodings);
}

std::string Stats::timing_summary() const {
  return format(
      "Batched inside-outside: iterations=%d encode=%.1fms upload=%.1fms weights=%.1fms device=%.1fms "
      "(h2d=%.1fms compute=%.1fms d2h=%.1fms) counts=%.1fms update=%.1fms",
      iterations, encode_ms, upload_ms, weights_ms, device_call_ms, to_device_ms, compute_ms, from_device_ms,
      counts_ms, update_ms);
}

void inside_outside(const parser::Charts& charts, models::Model& model, double threshold,
                    const models::LikelihoodListener& listener, util::ThreadPool& pool, Backend& backend,
                    Stats* stats_out, Session* session) {
  const config::Configuration& configuration = model.configuration();
  if (configuration.train_k != 1 || configuration.viterbi) {
    throw std::invalid_argument("The batched inside-outside only supports trainK=1 and viterbi=false");
  }
  auto* argument_model = dynamic_cast<models::ArgumentModel*>(&model);
  if (argument_model == nullptr) {
    throw std::invalid_argument("The batched inside-outside only supports the argument models");
  }

  Stats stats;
  // The forests of the last call, if they are still these.
  Session alone;
  if (session == nullptr) {
    session = &alone;
  }
  if (session->state == nullptr || session->state->backend != backend.description() ||
      session->state->charts != &charts || session->state->sentences != charts.size() ||
      !session->state->plan.fits(*argument_model)) {
    session->state.reset();  // frees the device first
    session->state = std::make_unique<Session::State>();
    session->state->backend = backend.description();
    session->state->charts = &charts;
    session->state->sentences = charts.size();
    session->state->plan = encode_all(charts, *argument_model, pool, backend, stats);
    session->state->sizes = stats;
  } else {
    stats = session->state->sizes;
    stats.encodings = 0;
    stats.encode_ms = stats.upload_ms = 0;
  }
  Plan& plan = session->state->plan;
  std::vector<double> weights;
  std::vector<double> sentence_ll;
  std::vector<double> type_log_counts;
  std::array<double, 3> device_ms{};
  double previous = lg::kZero;
  Timer timer;
  for (int iteration = 0; iteration <= configuration.max_iterations; ++iteration) {
    if (!plan.fits(*argument_model)) {  // the model went from tags to words
      plan = Plan{};                    // frees the device first
      plan = encode_all(charts, *argument_model, pool, backend, stats);
      session->state->sizes = stats;
    }
    learning::CountsArray counts;
    for (learning::Distribution* distribution : model.distributions()) {
      counts.add_dist(*distribution);
    }
    model.ll.clear();
    timer.lap();
    for (Chunk& chunk : plan.chunks) {
      const ForestTopology& t = chunk.batch.topology;
      chunk.batch.type_weights(model, weights);
      stats.weights_ms += timer.lap();

      sentence_ll.resize(static_cast<std::size_t>(t.sentences));
      type_log_counts.resize(weights.size());
      if (chunk.device != nullptr) {
        chunk.device->run(weights, sentence_ll, type_log_counts, device_ms);
      } else {
        backend.upload(t)->run(weights, sentence_ll, type_log_counts, device_ms);
      }
      stats.device_call_ms += timer.lap();
      stats.to_device_ms += device_ms[0];
      stats.compute_ms += device_ms[1];
      stats.from_device_ms += device_ms[2];

      for (std::size_t s = 0; s < sentence_ll.size(); ++s) {
        if (t.sent_root_node[s] < 0) {
          continue;
        }
        const double ll = sentence_ll[s];
        if (ll > lg::kOne || ll == lg::kZero || std::isnan(ll)) {
          throw math::MathError("Inside P (" + std::to_string(ll) + ") invalid for parseable sentence " +
                                std::to_string(chunk.first_sentence + s));
        }
        model.ll.push_back(ll);
      }
      chunk.batch.add_counts(model, type_log_counts, counts);
      stats.counts_ms += timer.lap();
    }
    counts.update_distributions();
    stats.counts_ms += timer.lap();
    stats.iterations += 1;

    const double likelihood = lg::sorted_product(model.ll);
    if (listener) {
      listener(likelihood);
    }
    const double change = std::abs((previous - likelihood) / previous);
    if (change < threshold || lg::equal(previous, likelihood)) {
      break;
    }
    if (likelihood == lg::kZero) {  // none of the sentences has a parse
      break;
    }
    previous = likelihood;
    timer.lap();
    model.update();
    stats.update_ms += timer.lap();
  }
  if (stats_out != nullptr) {
    *stats_out = stats;
  }
}

}  // namespace ccgi::cuda
