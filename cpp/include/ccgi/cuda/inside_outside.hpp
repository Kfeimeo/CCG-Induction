#pragma once

#include <memory>
// Expectation maximisation with the inside-outside pass on a device
// (CCGInduction.learning.cuda.CudaInsideOutside, CudaTimingStats).
#include <string>

#include "ccgi/cuda/backend.hpp"
#include "ccgi/models/model.hpp"

namespace ccgi::cuda {

/// What a call of inside_outside did and how long its parts took.
struct Stats {
  int iterations = 0;
  int encodings = 0;       // 1, plus one each time the model switched between tags and words
  int chunks = 0;
  int resident_chunks = 0;  // kept on the device between iterations
  long long sentences = 0;
  long long nodes = 0;
  long long internal_nodes = 0;
  long long edges = 0;
  long long in_edges = 0;
  int max_bottom_level = 0;
  int max_top_level = 0;
  int max_parameters = 0;
  int max_count_slots = 0;
  int max_edge_types = 0;
  // Milliseconds.
  double encode_ms = 0;
  double upload_ms = 0;
  double weights_ms = 0;
  double device_call_ms = 0;  // the three below and the overhead of the call
  double to_device_ms = 0;
  double compute_ms = 0;
  double from_device_ms = 0;
  double counts_ms = 0;
  double update_ms = 0;

  [[nodiscard]] std::string forest_summary() const;
  [[nodiscard]] std::string timing_summary() const;
};

/// The forests of a corpus as a backend holds them, kept from one call of
/// inside_outside to the next. Only good while the charts, the grammar and
/// what the model generates stay as they are: reset() when anything but
/// the probabilities may have changed.
class Session {
 public:
  Session();
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;
  void reset();

  struct State;
  std::unique_ptr<State> state;
};

/// models::inside_outside with the forests scored by `backend`, in chunks of
/// configuration.cuda_batch_sentences sentences. Only for the argument
/// models, with train_k = 1 and without viterbi training. The pool encodes
/// the forests.
void inside_outside(const parser::Charts& charts, models::Model& model, double threshold,
                    const models::LikelihoodListener& listener, util::ThreadPool& pool, Backend& backend,
                    Stats* stats = nullptr, Session* session = nullptr);

}  // namespace ccgi::cuda
