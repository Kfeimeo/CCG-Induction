#include "ccgi/learning/distribution.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "ccgi/math/log.hpp"
#include "ccgi/util/java_text.hpp"

namespace ccgi::learning {

namespace lg = math::log;
using math::MathError;

namespace {

constexpr double kEpsilon = -20;  // Configuration.EPSILON

double sum_or_zero(const std::vector<double>& values) { return values.empty() ? lg::kZero : lg::sum(values); }

double at(const std::map<Pair, double>& map, const Pair& pair, const char* what) {
  const auto found = map.find(pair);
  if (found == map.end()) {
    throw MathError(std::string("No ") + what + " for an outcome of the distribution");
  }
  return found->second;
}

}  // namespace

// ---------------------------------------------------------------- Pair, Outcomes

Pair::Pair(std::initializer_list<std::int64_t> variables) {
  if (variables.size() > cond.size()) {
    throw std::invalid_argument("More than three conditioning variables");
  }
  std::copy(variables.begin(), variables.end(), cond.begin());
  size = static_cast<int>(variables.size());
}

std::int64_t Pair::variable(int i) const {
  if (i < 0 || i >= size) {
    throw std::out_of_range("No such conditioning variable");
  }
  return cond[static_cast<std::size_t>(i)];
}

double Outcomes::sum() const { return sum_or_zero(vals); }

void Outcomes::normalize() {
  const double divisor = sum();
  for (double& value : vals) {
    value = lg::div(value, divisor);
  }
}

void Outcomes::plus_one() {
  for (double& value : vals) {
    value = lg::add(value, lg::kOne);
  }
}

// ---------------------------------------------------------------- Distribution

void Distribution::add_context(const Pair& context, std::int64_t outcome) {
  contexts[context].insert(Pair(outcome, context));
}

bool Distribution::edited(const Pair& context) const {
  const auto found = counts_new_edited.find(context);
  return found != counts_new_edited.end() && found->second;
}

void Distribution::init() {
  initialized = true;
  if (contexts.empty()) {
    throw MathError("Creating empty distribution:\t" + identifier);
  }
  const std::map<Pair, double> old_counts = counts;
  probabilities.clear();
  if (configuration().uniform_prior) {
    update();
    return;
  }
  counts.clear();
  counts_new.clear();
  for (const auto& [context, outcomes] : contexts) {
    Outcomes full;
    for (const Pair& pair : outcomes) {
      const auto old = old_counts.find(pair);
      const double count = old != old_counts.end() ? lg::add(old->second, lg::kOne) : lg::kOne;
      counts[pair] = count;
      full.add(pair, count);
      counts_new[pair] = lg::kZero;
    }
    normalize(full);
    for (std::size_t i = 0; i < full.length(); ++i) {
      probabilities[full.pairs[i]] = full.vals[i];
    }
    counts_new_edited[context] = false;
  }
  counts_new_global_edited = false;
}

double Distribution::p(const Pair& pair) const { return at(probabilities, pair, "probability"); }

void Distribution::accumulate_count(const Pair& pair, double value) {
  if (value == lg::kZero) {
    throw MathError("Adding count of ZERO");
  }
  const auto [slot, added] = counts_new.try_emplace(pair, value);
  if (added) {
    counts_new_global_edited = true;
  } else {
    slot->second = lg::add(slot->second, value);
  }
  counts_new_edited[pair.context()] = true;
}

void Distribution::prior_counts(const Pair& pair, double value) {
  if (value == lg::kZero) {
    throw MathError("Adding count of ZERO");
  }
  const auto [slot, added] = counts_new.try_emplace(pair, value);
  if (added) {
    counts_new_edited[pair.context()] = true;
    counts_new_global_edited = true;
  } else {
    slot->second = lg::add(slot->second, value);
  }
  counts[pair] = lg::kZero;
}

void Distribution::update() {
  for (const auto& [context, outcomes] : contexts) {
    if (edited(context)) {
      Outcomes full;
      for (const Pair& pair : outcomes) {
        const double count = at(counts_new, pair, "count");
        counts[pair] = count;
        counts_new[pair] = lg::kZero;
        full.add(pair, count);
      }
      if (dirichlet_prior) {
        full.plus_one();
      }
      normalize(full);
      for (std::size_t i = 0; i < full.length(); ++i) {
        probabilities[full.pairs[i]] = full.vals[i];
      }
    }
    counts_new_edited[context] = false;
  }
  counts_new_global_edited = false;
}

void Distribution::normalize(Outcomes& outcomes) const {
  const double small = configuration().small_rule;
  const double divisor = outcomes.sum();
  if (divisor == lg::kZero) {
    throw MathError("Divisor in normalization == 0");
  }
  std::vector<double> below;
  std::vector<double> true_values;
  std::vector<std::size_t> above;
  for (std::size_t i = 0; i < outcomes.length(); ++i) {
    double v = lg::div(outcomes.vals[i], divisor);
    if (lg::is_one(v)) {
      v = lg::kOne;
    }
    if (v <= small) {
      true_values.push_back(v);
      v = small;
      below.push_back(small);
    } else {
      above.push_back(i);
    }
    outcomes.vals[i] = v;
  }
  const double raised = sum_or_zero(below);
  const double was = sum_or_zero(true_values);
  if (!lg::equal(raised, was) && raised > was) {
    normalize_recursive(outcomes, above, lg::try_subtract(raised, was));
  }
  if (std::abs(outcomes.sum()) > .0001) {
    throw MathError("Doesn't sum to ONE: " + identifier);
  }
}

// Takes the mass that raising small outcomes added from the others, evenly.
void Distribution::normalize_recursive(Outcomes& outcomes, const std::vector<std::size_t>& above, double mass) const {
  if (above.empty()) {
    throw MathError("Out of outcomes to use for normalization");
  }
  const double small = configuration().small_rule;
  const double increment = lg::div(mass, std::log(static_cast<double>(above.size())));
  const double test = lg::add(increment, small);
  std::vector<std::size_t> next;
  double left = mass;
  for (const std::size_t i : above) {
    if (outcomes.vals[i] > test) {
      outcomes.vals[i] = lg::subtract(outcomes.vals[i], increment);
      left = lg::subtract(left, increment);
      next.push_back(i);
    } else {
      const double difference = lg::subtract(outcomes.vals[i], small);
      outcomes.vals[i] = small;
      left = lg::subtract(left, difference);
    }
    if (left == lg::kZero) {
      return;
    }
  }
  if (left > kEpsilon) {
    normalize_recursive(outcomes, next, left);
  }
}

void Distribution::clean() {
  std::vector<Pair> zeros;
  for (const auto& [pair, count] : counts) {
    if (count == lg::kZero) {
      zeros.push_back(pair);
    }
  }
  for (const Pair& pair : zeros) {
    counts.erase(pair);
    counts_new.erase(pair);
    counts_new_edited.erase(pair);
    const auto context = contexts.find(pair.context());
    if (context != contexts.end()) {
      context->second.erase(pair);
    }
  }
  std::erase_if(contexts, [](const auto& entry) { return entry.second.empty(); });
}

// ---------------------------------------------------------------- PYDistribution

double PYDistribution::alpha(std::size_t outcomes, const Pair& context) const {
  if (!configuration().alpha_scheme) {
    return std::log(alpha_power_);
  }
  if (truncate_) {
    return std::log(std::pow(static_cast<double>(outcomes), alpha_power_));
  }
  const auto support = support_.find(context);
  if (support == support_.end()) {
    throw MathError("No support for a context of " + identifier);
  }
  return std::log(std::pow(static_cast<double>(support->second), alpha_power_));
}

void PYDistribution::init_from(PYDistribution& beta) {
  initialized = true;
  base = &beta;
  const std::map<Pair, double> old_counts = std::move(counts_new);
  counts_new.clear();
  counts.clear();
  const double small = configuration().small_rule;
  for (const auto& [context, outcomes] : contexts) {
    const Pair backed_off = owner().backoff(context, *this);
    const auto support = beta.support_.find(backed_off);
    if (support == beta.support_.end()) {
      throw MathError(identifier + ": a context is unknown to its base " + beta.identifier);
    }
    support_[context] = support->second;
    Outcomes from_base;
    for (const Pair& pair : outcomes) {
      const auto old = old_counts.find(pair);
      counts[pair] = old != old_counts.end() ? lg::add(old->second, small) : small;
      counts_new[pair] = lg::kZero;
      from_base.add(pair, beta.p(backed_off, pair.outcome));
    }
    if (truncate_) {
      from_base.normalize();
    }
    for (std::size_t i = 0; i < from_base.length(); ++i) {
      probabilities[from_base.pairs[i]] = from_base.vals[i];
    }
    counts_new_edited[context] = false;
  }
  counts_new_global_edited = false;
}

void PYDistribution::init_sticks() {
  initialized = true;
  std::map<Pair, double> old_counts;
  std::map<Pair, double> old_counts2;
  double smooth;
  if (counts_new_global_edited) {
    old_counts = counts_new;  // where prior counts are accumulated
    old_counts2 = counts;
    smooth = lg::kZero;
  } else {
    old_counts = counts;
    smooth = lg::kOne;
  }
  probabilities.clear();
  counts.clear();
  counts_new.clear();
  for (const auto& [context, outcomes] : contexts) {
    support_[context] = static_cast<int>(outcomes.size());
    Outcomes full;
    for (const Pair& pair : outcomes) {
      const auto one = old_counts.find(pair);
      const auto two = old_counts2.find(pair);
      double count = smooth;
      if (one != old_counts.end() && two != old_counts2.end()) {
        count = lg::add(lg::add(one->second, two->second), smooth);
      } else if (one != old_counts.end()) {
        count = lg::add(one->second, smooth);
      }
      counts[pair] = count;
      full.add(pair, count);
      counts_new[pair] = lg::kZero;
    }
    normalize(full);
    for (std::size_t i = 0; i < full.length(); ++i) {
      probabilities[full.pairs[i]] = full.vals[i];
    }
    counts_new_edited[context] = false;
  }
  counts_new_global_edited = false;
}

void PYDistribution::store(const Outcomes& full) {
  for (std::size_t i = 0; i < full.length(); ++i) {
    double v = full.vals[i];
    if (lg::is_one(v) || (full.length() == 1 && v > 0 && v < 1E-10)) {
      v = lg::kOne;
    }
    probabilities[full.pairs[i]] = v;
    if (v > lg::kOne) {
      throw MathError("Invalid Probability: " + std::to_string(v) + " in " + identifier);
    }
  }
}

void PYDistribution::update_variational_no_base() {
  const double small = configuration().small_rule;
  for (const auto& [context, outcomes] : contexts) {
    if (edited(context)) {
      Outcomes full;
      for (const Pair& pair : outcomes) {
        const double count = at(counts_new, pair, "count");
        counts[pair] = count;
        counts_new[pair] = lg::kZero;
        full.add(pair, count);
      }
      counts_new_edited[context] = false;
      const double a = std::log(alpha_power_);
      const double divisor =
          math::digamma(lg::add(full.sum(), lg::mul(std::log(static_cast<double>(full.length())), a)));
      for (double& value : full.vals) {
        const double count = lg::add(std::max(value, small), a);
        value = lg::div(math::digamma(count), divisor);
      }
      store(full);
    }
    counts_new_global_edited = false;
  }
}

void PYDistribution::update_variational() {
  if (base == nullptr) {
    throw MathError(identifier + " has no base distribution");
  }
  const double small = configuration().small_rule;
  for (const auto& [context, outcomes] : contexts) {
    if (edited(context)) {
      const Pair backed_off = owner().backoff(context, *this);
      Outcomes full;
      Outcomes beta;
      for (const Pair& pair : outcomes) {
        const double count = at(counts_new, pair, "count");
        counts[pair] = count;
        counts_new[pair] = lg::kZero;
        full.add(pair, count);
        beta.add(pair, base->p(backed_off, pair.outcome));
      }
      if (truncate_) {
        beta.normalize();
      }
      counts_new_edited[context] = false;

      for (double& value : full.vals) {
        if (value < discount_) {
          value = lg::add(discount_, small);
        }
      }
      const double a = alpha(full.length(), context);
      const double kd = std::log(static_cast<double>(full.length()) * std::exp(discount_));
      const double base_measure = lg::add(a, kd);
      const double divisor = math::digamma(lg::add(full.sum(), a));
      for (std::size_t i = 0; i < full.length(); ++i) {
        double count = discount_ < full.vals[i] ? lg::subtract(full.vals[i], discount_) : small;  // C_z - d
        count = std::max(count, small);
        count = lg::add(count, lg::mul(beta.vals[i], base_measure));
        full.vals[i] = lg::div(math::digamma(count), divisor);
      }
      if (truncate_) {
        normalize(full);
      }
      store(full);
    }
    counts_new_global_edited = false;
  }
}

double PYDistribution::p(const Pair& pair) const {
  const auto known = probabilities.find(pair);
  if (known != probabilities.end()) {
    return known->second;
  }
  if (base == nullptr) {
    return configuration().small_rule;
  }
  const Pair context = pair.context();
  const double from_base = base->p(owner().backoff(pair, *this), pair.outcome);
  const auto outcomes = contexts.find(context);
  if (outcomes == contexts.end()) {
    return from_base;
  }
  double total = lg::kZero;
  for (const Pair& other : outcomes->second) {
    total = lg::add(total, at(counts, other, "count"));
  }
  const double a = alpha(outcomes->second.size(), context);
  total = math::digamma(lg::add(total, a));
  const double count = math::digamma(lg::add(configuration().small_rule, lg::mul(a, from_base)));
  return lg::div(count, total);
}

void PYDistribution::new_sticks() {
  const double small = configuration().small_rule;
  for (const auto& [context, outcomes] : contexts) {
    Outcomes full;
    Outcomes beta;
    double old_sum = lg::kZero;
    const Pair backed_off = base != nullptr ? owner().backoff(context, *this) : Pair();
    for (const Pair& pair : outcomes) {
      const auto count = counts.find(pair);
      if (count != counts.end() && count->second != lg::kZero) {
        full.add(pair, count->second);
        old_sum = lg::add(old_sum, count->second);
      } else {
        full.add(pair, small);
      }
      // Without a base: uniform over a fictitious vocabulary.
      beta.add(pair, base != nullptr ? base->p(backed_off, pair.outcome) : small);
    }
    if (base != nullptr) {
      if (truncate_) {
        beta.normalize();
      }
      if (!support_.contains(context)) {
        const auto support = base->support_.find(backed_off);
        if (support == base->support_.end()) {
          throw MathError(identifier + ": a context is unknown to its base " + base->identifier);
        }
        support_[context] = support->second;
      }
    } else {
      support_[context] = static_cast<int>(full.length());
    }
    old_sum = lg::add(old_sum, small);
    const double a = std::log(alpha_power_);
    const double kd = std::log(static_cast<double>(full.length()) * std::exp(discount_));
    const double base_measure = lg::add(a, kd);
    const double divisor = math::digamma(lg::add(old_sum, a));
    for (std::size_t i = 0; i < full.length(); ++i) {
      const double count = lg::add(full.vals[i], lg::mul(beta.vals[i], base_measure));
      counts_new[full.pairs[i]] = lg::kZero;
      counts[full.pairs[i]] = count;
      probabilities[full.pairs[i]] = std::max(lg::div(math::digamma(count), divisor), small);
    }
  }
}

double PYDistribution::kl_divergence(const Pair& context) const {
  if (base == nullptr) {
    return -1;
  }
  const Pair backed_off = owner().backoff(context, *this);
  std::vector<double> b;
  std::vector<double> l;
  double b_sum = 0;
  for (const Pair& pair : contexts.at(context)) {
    b.push_back(std::exp(base->p(backed_off, pair.outcome)));
    b_sum += b.back();
    l.push_back(std::exp(at(probabilities, pair, "probability")));
  }
  double kl = 0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    const double p = b[i] / b_sum;
    kl += std::log(p / l[i]) * p;
  }
  return kl;
}

// ---------------------------------------------------------------- CountsArray

void CountsArray::add(Distribution& distribution, const Pair& pair, double value) {
  if (value == lg::kZero) {
    throw MathError(distribution.identifier + "\tAdding count of ZERO");
  }
  const auto [slot, added] = counts_[&distribution].try_emplace(pair, value);
  if (!added) {
    slot->second = lg::add(slot->second, value);
  }
}

void CountsArray::add_all(const CountsArray& other) {
  for (const auto& [distribution, pairs] : other.counts_) {
    std::map<Pair, double>& mine = counts_[distribution];
    for (const auto& [pair, value] : pairs) {
      const auto [slot, added] = mine.try_emplace(pair, value);
      if (!added) {
        slot->second = lg::add(slot->second, value);
      }
    }
  }
}

void CountsArray::update_distributions() const {
  for (const auto& [distribution, pairs] : counts_) {
    for (const auto& [pair, value] : pairs) {
      distribution->accumulate_count(pair, value);
    }
  }
}

void CountsArray::update_changed_distributions() const {
  // Java walks a hash map of the distributions, and a distribution reads
  // the probabilities of its base as they are at that moment: the same
  // order here. The table doubles when three quarters are in use.
  std::size_t buckets = 16;
  while (counts_.size() * 4 >= buckets * 3) {
    buckets *= 2;
  }
  std::vector<std::pair<std::size_t, Distribution*>> order;
  for (const auto& [distribution, pairs] : counts_) {
    if (!pairs.empty()) {
      const auto hash = static_cast<std::uint32_t>(util::java_string_hash(distribution->identifier));
      order.emplace_back(((hash ^ (hash >> 16)) & 0x7fffffffu) & (buckets - 1), distribution);
    }
  }
  std::sort(order.begin(), order.end(), [](const auto& one, const auto& two) {
    return one.first != two.first ? one.first < two.first : one.second->identifier < two.second->identifier;
  });
  for (const auto& [bucket, distribution] : order) {
    auto* smoothed = dynamic_cast<PYDistribution*>(distribution);
    if (smoothed == nullptr) {
      throw MathError(distribution->identifier + " cannot be estimated anew");
    }
    for (const auto& [pair, value] : counts_.at(distribution)) {
      smoothed->accumulate_count(pair, value);
    }
    if (smoothed->identifier.find("base") != std::string::npos) {
      smoothed->update_mle();
    } else {
      smoothed->update_variational();
    }
    smoothed->clean();
  }
}

void CountsArray::prior_counts() const {
  for (const auto& [distribution, pairs] : counts_) {
    for (const auto& [pair, value] : pairs) {
      distribution->prior_counts(pair, value);
    }
  }
}

void CountsArray::clear() {
  for (auto& [distribution, pairs] : counts_) {
    pairs.clear();
  }
}

const std::map<Pair, double>* CountsArray::of(const Distribution& distribution) const {
  const auto found = counts_.find(const_cast<Distribution*>(&distribution));
  return found == counts_.end() ? nullptr : &found->second;
}

}  // namespace ccgi::learning

// ---------------------------------------------------------------- saved models

namespace ccgi::learning {

namespace {

void write_pair(io::ArchiveWriter& out, const Pair& pair) {
  out.integer(pair.size);
  for (int i = 0; i < pair.size; ++i) {
    out.integer(pair.cond[static_cast<std::size_t>(i)]);
  }
  out.integer(pair.outcome);
}

Pair read_pair(io::ArchiveReader& in) {
  Pair pair;
  const std::int64_t size = in.integer();
  if (size < 0 || size > static_cast<std::int64_t>(pair.cond.size())) {
    throw io::ArchiveError("damaged model: a context");
  }
  pair.size = static_cast<int>(size);
  for (int i = 0; i < pair.size; ++i) {
    pair.cond[static_cast<std::size_t>(i)] = in.integer();
  }
  pair.outcome = in.integer();
  return pair;
}

void write_values(io::ArchiveWriter& out, const std::map<Pair, double>& values) {
  out.size(values.size());
  for (const auto& [pair, value] : values) {
    write_pair(out, pair);
    out.real(value);
  }
}

std::map<Pair, double> read_values(io::ArchiveReader& in) {
  std::map<Pair, double> values;
  for (std::size_t n = in.size(); n > 0; --n) {
    const Pair pair = read_pair(in);
    values[pair] = in.real();
  }
  return values;
}

}  // namespace

void Distribution::save(io::ArchiveWriter& out) const {
  out.boolean(dirichlet_prior);
  out.boolean(initialized);
  out.size(contexts.size());
  for (const auto& [context, outcomes] : contexts) {
    write_pair(out, context);
    out.size(outcomes.size());
    for (const Pair& outcome : outcomes) {
      write_pair(out, outcome);
    }
  }
  write_values(out, counts);
  write_values(out, probabilities);
  write_values(out, counts_new);
  out.size(counts_new_edited.size());
  for (const auto& [context, edited_now] : counts_new_edited) {
    write_pair(out, context);
    out.boolean(edited_now);
  }
  out.boolean(counts_new_global_edited);
}

void Distribution::load(io::ArchiveReader& in) {
  dirichlet_prior = in.boolean();
  initialized = in.boolean();
  contexts.clear();
  for (std::size_t n = in.size(); n > 0; --n) {
    std::set<Pair>& outcomes = contexts[read_pair(in)];
    for (std::size_t m = in.size(); m > 0; --m) {
      outcomes.insert(read_pair(in));
    }
  }
  counts = read_values(in);
  probabilities = read_values(in);
  counts_new = read_values(in);
  counts_new_edited.clear();
  for (std::size_t n = in.size(); n > 0; --n) {
    const Pair context = read_pair(in);
    counts_new_edited[context] = in.boolean();
  }
  counts_new_global_edited = in.boolean();
}

void PYDistribution::save(io::ArchiveWriter& out) const {
  Distribution::save(out);
  out.real(alpha_power_);
  out.real(discount_);
  out.boolean(truncate_);
  out.size(support_.size());
  for (const auto& [context, size] : support_) {
    write_pair(out, context);
    out.integer(size);
  }
}

void PYDistribution::load(io::ArchiveReader& in) {
  Distribution::load(in);
  alpha_power_ = in.real();
  discount_ = in.real();
  truncate_ = in.boolean();
  support_.clear();
  for (std::size_t n = in.size(); n > 0; --n) {
    const Pair context = read_pair(in);
    support_[context] = static_cast<int>(in.integer());
  }
}

}  // namespace ccgi::learning
