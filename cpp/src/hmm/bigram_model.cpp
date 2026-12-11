#include "ccgi/hmm/bigram_model.hpp"

#include <cmath>
#include <filesystem>
#include <map>
#include <random>
#include <string>

#include "ccgi/io/archive.hpp"
#include "ccgi/math/log.hpp"

namespace ccgi::hmm {

namespace lg = math::log;
using learning::CountsArray;
using learning::Pair;

// ---------------------------------------------------------------- Trellis

Trellis::Trellis(std::vector<std::int64_t> words, int clusters)
    : final_state(lg::kZero),
      start_state(lg::kZero),
      words_(std::move(words)),
      clusters_(clusters),
      alpha_(words_.size() * static_cast<std::size_t>(clusters), lg::kZero),
      beta_(alpha_.size(), lg::kZero) {}

void Trellis::add_alpha(int position, int cluster, double value) {
  double& slot = alpha_[index(position, cluster)];
  slot = lg::add(slot, value);
}

void Trellis::add_beta(int position, int cluster, double value) {
  double& slot = beta_[index(position, cluster)];
  slot = lg::add(slot, value);
}

void Trellis::clear() {
  alpha_.assign(alpha_.size(), lg::kZero);
  beta_.assign(beta_.size(), lg::kZero);
  final_state = lg::kZero;
  start_state = lg::kZero;
}

// ---------------------------------------------------------------- BigramModel

BigramModel::BigramModel(data::Sentences& sentences, grammar::Grammar& grammar)
    : p_tag_prev(*this, "p_Tag$prev", grammar.configuration(), grammar.configuration().alpha_power.at(0), 0.0, false),
      p_word_tag(*this, "p_Word$tag", grammar.configuration(), grammar.configuration().alpha_power.at(1), 0.0, false),
      sentences_(&sentences),
      grammar_(&grammar),
      clusters_(grammar.configuration().num_clusters),
      unk_(grammar.lex("UNK")) {
  sentences.load_into_memory();
  learn_words();
  for (const auto& sentence : sentences.all()) {
    data_.push_back(trellis(*sentence));
  }
}

Trellis BigramModel::trellis(const data::Sentence& sentence) const {
  std::vector<std::int64_t> words;
  for (int i = 0; i < sentence.length(); ++i) {
    const std::int64_t raw = sentence.get(i).raw_word();
    words.push_back(grammar_->learned_words.contains(raw) ? raw : unk_);
  }
  return Trellis(std::move(words), clusters_);
}

void BigramModel::learn_words() {
  const config::Configuration& c = grammar_->configuration();
  if (!grammar_->learned_words.empty()) {
    return;
  }
  if (c.lex_freq == 0 && c.noun_freq == 0 && c.verb_freq == 0 && c.func_freq == 0) {
    return;
  }
  std::map<std::int64_t, int> frequency;
  if (c.lex_freq != 0) {
    for (const auto& sentence : sentences_->all()) {
      for (int k = 0; k < sentence->length(); ++k) {
        ++frequency[sentence->get(k).raw_word()];
      }
    }
  }
  for (const auto& [word, count] : frequency) {
    if (count >= c.lex_freq) {
      grammar_->learned_words.insert(word);
    }
  }
}

void BigramModel::create_contexts() {
  for (const Trellis& trellis : data_) {
    for (int i = 0; i < trellis.length(); ++i) {
      for (int k = 0; k < clusters_; ++k) {
        p_word_tag.add_context({k}, trellis.word(i));
      }
    }
  }
  for (int current = 0; current < clusters_; ++current) {
    p_tag_prev.add_context({kBoundary}, current);
    p_tag_prev.add_context({current}, kBoundary);
    for (int next = 0; next < clusters_; ++next) {
      p_tag_prev.add_context({current}, next);
    }
  }
}

void BigramModel::init(std::uint64_t seed) {
  create_contexts();
  p_word_tag.init();
  p_tag_prev.init();  // stays uniform
  std::mt19937_64 random(seed);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  for (const std::int64_t word : grammar_->learned_words) {
    for (int c = 0; c < clusters_; ++c) {
      p_word_tag.accumulate_count(Pair(word, {c}), std::log(1 + uniform(random)));
    }
  }
  p_word_tag.update_variational_no_base();
  initialized = true;
}

void BigramModel::init_from_data() {
  create_contexts();
  p_word_tag.init();
  p_tag_prev.init();
  for (const auto& sentence : sentences_->all()) {
    int previous = kBoundary;
    for (int i = 0; i < sentence->length(); ++i) {
      const data::LexicalToken& token = sentence->get(i);
      int cluster = std::stoi(grammar_->tagset().name(token.induced()));
      if (cluster == -1) {
        cluster = clusters_;
      }
      p_word_tag.accumulate_count(Pair(token.raw_word(), {cluster}), lg::kOne);
      p_tag_prev.accumulate_count(Pair(cluster, {previous}), lg::kOne);
      previous = cluster;
    }
    p_tag_prev.accumulate_count(Pair(kBoundary, {previous}), lg::kOne);
  }
  update();
  initialized = true;
}

Pair BigramModel::backoff(const Pair& /*context*/, const learning::Distribution& /*distribution*/) const {
  return {kBoundary};
}

void BigramModel::update() {
  p_word_tag.update_variational_no_base();
  p_tag_prev.update_variational_no_base();
}

int BigramModel::train(const std::function<void(double)>& listener) {
  if (!initialized) {
    init();
  }
  const double threshold = grammar_->configuration().threshold;
  double old_ll = lg::kZero;
  for (int round = 0; round < kMaxRounds; ++round) {
    ll.clear();
    CountsArray accumulated;
    accumulated.add_dist(p_tag_prev);
    accumulated.add_dist(p_word_tag);
    for (Trellis& trellis : data_) {
      trellis.clear();
      forward(trellis);
      backward(trellis);
      counts(trellis, accumulated);
    }
    const double new_ll = -lg::sorted_product(ll);
    if (listener) {
      listener(new_ll);
    }
    const double change = (old_ll - new_ll) / old_ll;
    if (change < threshold && !std::isnan(change) && !std::isinf(old_ll)) {
      return round;
    }
    old_ll = new_ll;
    accumulated.update_distributions();
    update();
  }
  return kMaxRounds;
}

void BigramModel::forward(Trellis& trellis) {
  const int n = trellis.length();
  for (int current = 0; current < clusters_; ++current) {
    trellis.add_alpha(0, current, lg::mul(p_transition(kBoundary, current), p_emit(trellis.word(0), current)));
  }
  for (int w = 1; w < n; ++w) {
    for (int previous = 0; previous < clusters_; ++previous) {
      for (int current = 0; current < clusters_; ++current) {
        trellis.add_alpha(w, current,
                          lg::mul(trellis.alpha(w - 1, previous), p_transition(previous, current),
                                  p_emit(trellis.word(w), current)));
      }
    }
  }
  for (int previous = 0; previous < clusters_; ++previous) {
    trellis.final_state =
        lg::add(trellis.final_state, lg::mul(trellis.alpha(n - 1, previous), p_transition(previous, kBoundary)));
  }
  ll.push_back(trellis.final_state);
}

void BigramModel::backward(Trellis& trellis) const {
  const int n = trellis.length();
  for (int current = 0; current < clusters_; ++current) {
    trellis.add_beta(n - 1, current, p_transition(current, kBoundary));
  }
  for (int w = n - 2; w >= 0; --w) {
    for (int current = 0; current < clusters_; ++current) {
      for (int next = 0; next < clusters_; ++next) {
        trellis.add_beta(w, current,
                         lg::mul(trellis.beta(w + 1, next), p_transition(current, next),
                                 p_emit(trellis.word(w + 1), next)));
      }
    }
  }
  for (int current = 0; current < clusters_; ++current) {
    trellis.start_state = lg::add(
        trellis.start_state,
        lg::mul(trellis.beta(0, current), p_transition(kBoundary, current), p_emit(trellis.word(0), current)));
  }
  if (!lg::equal(trellis.start_state, trellis.final_state)) {
    throw math::MathError("Should match: " + std::to_string(trellis.start_state) + "\t" +
                          std::to_string(trellis.final_state));
  }
}

void BigramModel::counts(const Trellis& trellis, CountsArray& counts) {
  const int n = trellis.length();
  const double likelihood = trellis.final_state;
  // As in the reference, the first transition of a one word sentence is not counted.
  if (n > 1) {
    for (int next = 0; next < clusters_; ++next) {
      counts.add(p_tag_prev, {kBoundary}, next,
                 lg::div(lg::mul(p_transition(kBoundary, next), p_emit(trellis.word(0), next), trellis.beta(0, next)),
                         likelihood));
    }
  }
  for (int w = 0; w < n - 1; ++w) {
    for (int current = 0; current < clusters_; ++current) {
      counts.add(p_word_tag, {current}, trellis.word(w),
                 lg::div(lg::mul(trellis.alpha(w, current), trellis.beta(w, current)), likelihood));
      for (int next = 0; next < clusters_; ++next) {
        counts.add(p_tag_prev, {current}, next,
                   lg::div(lg::mul(trellis.alpha(w, current), p_transition(current, next),
                                   p_emit(trellis.word(w + 1), next), trellis.beta(w + 1, next)),
                           likelihood));
      }
    }
  }
  for (int current = 0; current < clusters_; ++current) {
    counts.add(p_word_tag, {current}, trellis.word(n - 1),
               lg::div(lg::mul(trellis.alpha(n - 1, current), trellis.beta(n - 1, current)), likelihood));
    counts.add(p_tag_prev, {current}, kBoundary,
               lg::div(lg::mul(trellis.alpha(n - 1, current), p_transition(current, kBoundary)), likelihood));
  }
}

std::vector<int> BigramModel::best_path(Trellis& trellis) const {
  const int n = trellis.length();
  trellis.clear();
  std::vector<std::vector<int>> from(static_cast<std::size_t>(n),
                                     std::vector<int>(static_cast<std::size_t>(clusters_), -1));
  for (int current = 0; current < clusters_; ++current) {
    trellis.add_alpha(0, current, lg::mul(p_transition(kBoundary, current), p_emit(trellis.word(0), current)));
  }
  for (int w = 1; w < n; ++w) {
    for (int previous = 0; previous < clusters_; ++previous) {
      for (int current = 0; current < clusters_; ++current) {
        const double value = lg::mul(trellis.alpha(w - 1, previous), p_transition(previous, current),
                                     p_emit(trellis.word(w), current));
        if (value > trellis.alpha(w, current)) {
          trellis.set_alpha(w, current, value);
          from[static_cast<std::size_t>(w)][static_cast<std::size_t>(current)] = previous;
        }
      }
    }
  }
  int last = -1;
  for (int current = 0; current < clusters_; ++current) {
    const double value = lg::mul(trellis.alpha(n - 1, current), p_transition(current, kBoundary));
    if (value > trellis.final_state) {
      trellis.final_state = value;
      last = current;
    }
  }
  if (last < 0) {
    throw math::MathError("No path through the sentence");
  }
  std::vector<int> path(static_cast<std::size_t>(n));
  path.back() = last;
  for (int w = n - 2; w >= 0; --w) {
    path[static_cast<std::size_t>(w)] =
        from[static_cast<std::size_t>(w + 1)][static_cast<std::size_t>(path[static_cast<std::size_t>(w + 1)])];
  }
  return path;
}

void BigramModel::viterbi() {
  for (const auto& sentence : sentences_->all()) {
    Trellis lattice = trellis(*sentence);
    const std::vector<int> path = best_path(lattice);
    for (int i = 0; i < sentence->length(); ++i) {
      sentence->get(i).set_induced(grammar_->tagset().intern(std::to_string(path[static_cast<std::size_t>(i)])));
    }
  }
}

std::string BigramModel::pretty_cond(const Pair& context, const learning::Distribution& /*distribution*/) const {
  return std::to_string(context.variable(0));
}

std::string BigramModel::pretty_outcome(std::int64_t outcome, const learning::Distribution& distribution) const {
  return &distribution == &p_word_tag ? grammar_->words().word(outcome) : std::to_string(outcome);
}

void BigramModel::print(std::string_view prefix) {
  const config::Configuration& c = grammar_->configuration();
  if (!c.print_models_verbose) {
    return;
  }
  p_tag_prev.print(c.folder, prefix);
  p_word_tag.print(c.folder, prefix);
}

namespace {
constexpr std::string_view kMagic = "ccgi-hmm";
constexpr std::int64_t kVersion = 1;
}  // namespace

void BigramModel::save(const std::string& file) const {
  io::ArchiveWriter out{std::filesystem::path(file)};
  out.text(kMagic);
  out.integer(kVersion);
  out.integer(clusters_);
  p_tag_prev.save(out);
  p_word_tag.save(out);
  out.boolean(initialized);
  out.close();
}

void BigramModel::load(const std::string& file) {
  io::ArchiveReader in{std::filesystem::path(file)};
  if (in.text() != kMagic || in.integer() != kVersion) {
    throw io::ArchiveError(file + " is not a tagging model of this program");
  }
  if (in.integer() != clusters_) {
    throw io::ArchiveError(file + " has another number of clusters than NumClusters");
  }
  p_tag_prev.load(in);
  p_word_tag.load(in);
  initialized = in.boolean();
}

}  // namespace ccgi::hmm
