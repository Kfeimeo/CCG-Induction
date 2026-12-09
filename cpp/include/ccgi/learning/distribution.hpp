#pragma once

// Conditional distributions estimated from expected counts
// (CCGInduction.learning.CondOutcomePair, Outcomes, Distribution,
// PYDistribution, CountsArray). All values are logarithms.

#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "ccgi/config/configuration.hpp"
#include "ccgi/io/archive.hpp"

namespace ccgi::learning {

/// Conditioning variables with an outcome, or the conditioning variables
/// alone (a context).
struct Pair {
  static constexpr std::int64_t kNoOutcome = -1;

  Pair() = default;
  Pair(std::initializer_list<std::int64_t> variables);
  Pair(std::int64_t outcome_id, const Pair& context_of) : cond(context_of.cond), size(context_of.size), outcome(outcome_id) {}

  std::array<std::int64_t, 3> cond{};
  int size = 0;
  std::int64_t outcome = kNoOutcome;

  [[nodiscard]] std::int64_t variable(int i) const;
  [[nodiscard]] Pair context() const { return Pair(kNoOutcome, *this); }
  friend auto operator<=>(const Pair&, const Pair&) = default;
};

/// The outcomes of one context with a value each.
struct Outcomes {
  std::vector<Pair> pairs;
  std::vector<double> vals;

  void add(const Pair& pair, double value) {
    pairs.push_back(pair);
    vals.push_back(value);
  }
  [[nodiscard]] std::size_t length() const noexcept { return pairs.size(); }
  /// log(0) when there are none.
  [[nodiscard]] double sum() const;
  void normalize();
  void plus_one();
};

class Distribution;

/// What a distribution asks of the model it belongs to.
class DistributionOwner {
 public:
  virtual ~DistributionOwner() = default;
  /// The context of its base distribution that a context of `distribution` backs off to.
  [[nodiscard]] virtual Pair backoff(const Pair& context, const Distribution& distribution) const = 0;
  /// A context and an outcome of `distribution` for people.
  [[nodiscard]] virtual std::string pretty_cond(const Pair& /*context*/, const Distribution& /*distribution*/) const {
    return "null";
  }
  [[nodiscard]] virtual std::string pretty_outcome(std::int64_t /*outcome*/,
                                                   const Distribution& /*distribution*/) const {
    return "null";
  }
};

/// Relative frequency estimates.
class Distribution {
 public:
  Distribution(const DistributionOwner& owner, std::string id, const config::Configuration& configuration)
      : identifier(std::move(id)), owner_(&owner), configuration_(&configuration) {}
  virtual ~Distribution() = default;
  Distribution(const Distribution&) = delete;
  Distribution& operator=(const Distribution&) = delete;

  const std::string identifier;
  bool dirichlet_prior = false;
  bool initialized = false;

  /// The outcomes seen with each context.
  std::map<Pair, std::set<Pair>> contexts;
  std::map<Pair, double> counts;             // of the last update
  std::map<Pair, double> probabilities;
  std::map<Pair, double> counts_new;         // being accumulated
  std::map<Pair, bool> counts_new_edited;    // by context
  bool counts_new_global_edited = false;

  void add_context(const Pair& context, std::int64_t outcome);
  /// Uniform over the outcomes of each context.
  void init();
  /// log P(outcome | context).
  [[nodiscard]] virtual double p(const Pair& pair) const;
  [[nodiscard]] double p(const Pair& context, std::int64_t outcome) const { return p(Pair(outcome, context)); }
  [[nodiscard]] bool contains(const Pair& context, std::int64_t outcome) const {
    return probabilities.contains(Pair(outcome, context));
  }
  void accumulate_count(const Pair& pair, double value);
  void prior_counts(const Pair& pair, double value);
  /// Relative frequencies of the accumulated counts, for the contexts that got any.
  void update();
  /// Writes the distribution with its counts as FOLDER/PREFIX.IDENTIFIER.N.gz,
  /// N counting the calls; for the distributions of tags and words also as
  /// a lexicon, P(category | word), with ".lex.gz". Nothing before init.
  void print(const std::filesystem::path& folder, std::string_view prefix);

  /// Drops outcomes without counts and contexts without outcomes.
  void clean();
  /// Normalises; no outcome is left with less than the smallest rule probability.
  void normalize(Outcomes& outcomes) const;

  /// Everything but the base of a PYDistribution, which its model restores.
  virtual void save(io::ArchiveWriter& out) const;
  virtual void load(io::ArchiveReader& in);

 protected:
  [[nodiscard]] const config::Configuration& configuration() const noexcept { return *configuration_; }
  [[nodiscard]] const DistributionOwner& owner() const noexcept { return *owner_; }
  [[nodiscard]] bool edited(const Pair& context) const;

 private:
  int print_count_ = 0;
  void normalize_recursive(Outcomes& outcomes, const std::vector<std::size_t>& above, double mass) const;

  const DistributionOwner* owner_;
  const config::Configuration* configuration_;
};

/// A distribution with a Pitman-Yor process prior (a Dirichlet process when
/// the discount is zero) around a base distribution; variational updates.
class PYDistribution final : public Distribution {
 public:
  using Distribution::Distribution;
  PYDistribution(const DistributionOwner& owner, std::string id, const config::Configuration& configuration,
                 double alpha_power, double discount, bool truncate)
      : Distribution(owner, std::move(id), configuration),
        alpha_power_(alpha_power),
        discount_(discount),
        truncate_(truncate) {}

  PYDistribution* base = nullptr;

  /// Concentration, log discount, and whether the base is renormalised over
  /// the outcomes of a context.
  void process_parameters(double alpha_power, double discount, bool truncate) {
    alpha_power_ = alpha_power;
    discount_ = discount;
    truncate_ = truncate;
  }
  /// Starts from the base distribution (Init).
  void init_from(PYDistribution& beta);
  /// Starts a base distribution from its prior counts, or uniformly.
  void init_sticks();
  void update_variational();
  void update_variational_no_base();
  void update_mle() { update(); }
  void new_sticks();
  using Distribution::p;
  [[nodiscard]] double p(const Pair& pair) const override;
  /// KL(base || this) over the outcomes of a context; -1 without a base.
  [[nodiscard]] double kl_divergence(const Pair& context) const;
  void save(io::ArchiveWriter& out) const override;
  void load(io::ArchiveReader& in) override;

 private:
  [[nodiscard]] double alpha(std::size_t outcomes, const Pair& context) const;
  void store(const Outcomes& full);

  double alpha_power_ = -1;
  double discount_ = -std::numeric_limits<double>::infinity();
  bool truncate_ = false;
  std::map<Pair, int> support_;
};

/// Expected counts by distribution, kept apart from the distributions until
/// they are handed over.
class CountsArray {
 public:
  CountsArray() = default;
  CountsArray(const CountsArray&) = default;
  CountsArray(CountsArray&&) = default;
  CountsArray& operator=(const CountsArray&) = default;
  CountsArray& operator=(CountsArray&&) = default;
  virtual ~CountsArray() = default;

  /// Starts the counts of a distribution, dropping what was there (CountsArray.addDist).
  void add_dist(Distribution& distribution) { counts_[&distribution].clear(); }
  /// Virtual for the encoder of forest batches, which records what a model counts.
  virtual void add(Distribution& distribution, const Pair& pair, double value);
  void add(Distribution& distribution, const Pair& context, std::int64_t outcome, double value) {
    add(distribution, Pair(outcome, context), value);
  }
  void add_all(const CountsArray& other);
  /// Hands the counts over as the counts of this iteration ...
  void update_distributions() const;
  /// Gives every distribution with counts its counts and estimates it anew:
  /// base distributions from relative frequencies, the others
  /// variationally; outcomes left without counts are dropped (RemapTags).
  /// The distributions must be PYDistributions.
  void update_changed_distributions() const;
  /// ... or as prior counts.
  void prior_counts() const;
  void clear();
  [[nodiscard]] const std::map<Pair, double>* of(const Distribution& distribution) const;

 private:
  std::map<Distribution*, std::map<Pair, double>> counts_;
};

}  // namespace ccgi::learning
