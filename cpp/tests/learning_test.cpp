#include <gtest/gtest.h>

#include <cmath>

#include "ccgi/learning/distribution.hpp"
#include "ccgi/math/log.hpp"

namespace {

using namespace ccgi;
using learning::CountsArray;
using learning::Distribution;
using learning::Outcomes;
using learning::Pair;
using learning::PYDistribution;
namespace lg = math::log;

// Every context backs off to the one context of the base distribution.
struct Owner : learning::DistributionOwner {
  Pair backoff(const Pair& /*context*/, const Distribution& /*distribution*/) const override { return Pair{0}; }
};

double total(const Distribution& d, const Pair& context) {
  double sum = 0;
  for (const Pair& pair : d.contexts.at(context)) {
    sum += std::exp(d.p(pair));
  }
  return sum;
}

TEST(Pair, ContextAndOutcome) {
  const Pair context{4, 5};
  const Pair pair(9, context);
  EXPECT_EQ(pair.outcome, 9);
  EXPECT_EQ(pair.variable(0), 4);
  EXPECT_EQ(pair.variable(1), 5);
  EXPECT_THROW(static_cast<void>(pair.variable(2)), std::out_of_range);
  EXPECT_EQ(pair.context(), context);
  EXPECT_NE(pair, context);
  EXPECT_NE(Pair{4}, (Pair{4, 0}));
  EXPECT_LT((Pair{1, 2}), (Pair{1, 3}));
}

TEST(Outcomes, SumAndNormalize) {
  Outcomes outcomes;
  EXPECT_EQ(outcomes.sum(), lg::kZero);
  outcomes.add(Pair(1, Pair{0}), std::log(1.0));
  outcomes.add(Pair(2, Pair{0}), std::log(3.0));
  EXPECT_NEAR(outcomes.sum(), std::log(4.0), 1e-12);
  outcomes.normalize();
  EXPECT_NEAR(std::exp(outcomes.vals[0]), 0.25, 1e-12);
  EXPECT_NEAR(std::exp(outcomes.vals[1]), 0.75, 1e-12);
  outcomes.plus_one();
  EXPECT_NEAR(std::exp(outcomes.vals[0]), 1.25, 1e-12);
}

TEST(Distribution, StartsUniformAndFollowsCounts) {
  const config::Configuration c;
  const Owner owner;
  Distribution d(owner, "d", c);
  EXPECT_THROW(d.init(), math::MathError);  // no contexts
  const Pair context{7};
  d.add_context(context, 1);
  d.add_context(context, 2);
  d.add_context(context, 2);
  d.add_context(Pair{8}, 1);
  d.init();
  EXPECT_NEAR(std::exp(d.p(context, 1)), 0.5, 1e-12);
  EXPECT_NEAR(std::exp(d.p(context, 2)), 0.5, 1e-12);
  EXPECT_EQ(d.p(Pair{8}, 1), lg::kOne);
  EXPECT_TRUE(d.contains(context, 2));
  EXPECT_FALSE(d.contains(context, 3));
  EXPECT_THROW(static_cast<void>(d.p(context, 3)), math::MathError);

  d.accumulate_count(Pair(1, context), std::log(3.0));
  d.accumulate_count(Pair(2, context), std::log(0.5));
  d.accumulate_count(Pair(2, context), std::log(0.5));
  EXPECT_THROW(d.accumulate_count(Pair(1, context), lg::kZero), math::MathError);
  d.update();
  EXPECT_NEAR(std::exp(d.p(context, 1)), 0.75, 1e-12);
  EXPECT_NEAR(std::exp(d.p(context, 2)), 0.25, 1e-12);
  EXPECT_EQ(d.p(Pair{8}, 1), lg::kOne);  // no counts: unchanged
  EXPECT_NEAR(std::exp(d.counts.at(Pair(1, context))), 3.0, 1e-12);

  // Without new counts nothing changes.
  d.update();
  EXPECT_NEAR(std::exp(d.p(context, 1)), 0.75, 1e-12);
}

TEST(Distribution, NoOutcomeFallsBelowTheSmallestProbability) {
  const config::Configuration c;
  const Owner owner;
  Distribution d(owner, "d", c);
  const Pair context{7};
  for (std::int64_t outcome = 1; outcome <= 3; ++outcome) {
    d.add_context(context, outcome);
  }
  d.init();
  d.accumulate_count(Pair(1, context), std::log(2.0));
  d.accumulate_count(Pair(2, context), std::log(2.0));
  d.accumulate_count(Pair(3, context), -60.0);
  d.update();
  EXPECT_EQ(d.p(context, 3), c.small_rule);
  EXPECT_NEAR(total(d, context), 1.0, 1e-9);
  EXPECT_LT(std::exp(d.p(context, 1)), 0.5);

  Outcomes nothing;
  nothing.add(Pair(1, context), lg::kZero);
  EXPECT_THROW(d.normalize(nothing), math::MathError);
}

TEST(Distribution, CleanDropsOutcomesWithoutCounts) {
  const config::Configuration c;
  const Owner owner;
  Distribution d(owner, "d", c);
  d.add_context(Pair{1}, 1);
  d.add_context(Pair{1}, 2);
  d.add_context(Pair{2}, 1);
  d.init();
  d.accumulate_count(Pair(1, Pair{1}), lg::kOne);
  d.accumulate_count(Pair(2, Pair{1}), -60.0);
  d.update();
  d.counts[Pair(1, Pair{2})] = lg::kZero;
  d.clean();
  EXPECT_EQ(d.contexts.size(), 1U);
  EXPECT_EQ(d.contexts.at(Pair{1}).size(), 2U);
}

TEST(CountsArray, CollectsAndHandsOver) {
  const config::Configuration c;
  const Owner owner;
  Distribution d(owner, "d", c);
  const Pair context{7};
  d.add_context(context, 1);
  d.add_context(context, 2);
  CountsArray one;
  CountsArray two;
  one.add(d, context, 1, std::log(1.0));
  one.add(d, context, 1, std::log(2.0));
  two.add(d, context, 1, std::log(1.0));
  two.add(d, Pair(2, context), std::log(4.0));
  EXPECT_THROW(one.add(d, context, 1, lg::kZero), math::MathError);
  one.add_all(two);
  ASSERT_NE(one.of(d), nullptr);
  EXPECT_NEAR(std::exp(one.of(d)->at(Pair(1, context))), 4.0, 1e-12);

  one.prior_counts();
  EXPECT_TRUE(d.counts_new_global_edited);
  EXPECT_EQ(d.counts.at(Pair(1, context)), lg::kZero);
  EXPECT_NEAR(std::exp(d.counts_new.at(Pair(2, context))), 4.0, 1e-12);

  d.init();  // forgets them: uniform
  EXPECT_NEAR(std::exp(d.p(context, 1)), 0.5, 1e-12);
  one.update_distributions();
  d.update();
  EXPECT_NEAR(std::exp(d.p(context, 1)), 0.5, 1e-12);
  one.clear();
  EXPECT_TRUE(one.of(d)->empty());
}

TEST(PYDistribution, BaseStartsFromPriorCountsOrUniform) {
  const config::Configuration c;
  const Owner owner;
  PYDistribution uniform(owner, "base", c, 10, lg::kZero, true);
  uniform.add_context(Pair{0}, 1);
  uniform.add_context(Pair{0}, 2);
  uniform.init_sticks();
  EXPECT_NEAR(std::exp(uniform.p(Pair{0}, 1)), 0.5, 1e-12);

  PYDistribution base(owner, "base", c, 10, lg::kZero, true);
  base.add_context(Pair{0}, 1);
  base.add_context(Pair{0}, 2);
  base.prior_counts(Pair(1, Pair{0}), std::log(3.0));
  base.prior_counts(Pair(2, Pair{0}), std::log(1.0));
  base.init_sticks();
  EXPECT_NEAR(std::exp(base.p(Pair{0}, 1)), 0.75, 1e-12);
  // Unknown outcomes of a distribution without a base get the smallest probability.
  EXPECT_EQ(base.p(Pair{0}, 3), c.small_rule);
}

TEST(PYDistribution, VariationalUpdateAroundItsBase) {
  const config::Configuration c;
  const Owner owner;
  const double alpha = 4;
  PYDistribution base(owner, "base", c, alpha, lg::kZero, true);
  PYDistribution d(owner, "d", c, alpha, lg::kZero, true);
  base.dirichlet_prior = true;
  const Pair context{7};
  for (std::int64_t outcome = 1; outcome <= 2; ++outcome) {
    base.add_context(Pair{0}, outcome);
    d.add_context(context, outcome);
  }
  base.add_context(Pair{0}, 3);
  base.init_sticks();
  d.init_from(base);
  // Renormalised over the outcomes of the context.
  EXPECT_NEAR(std::exp(d.p(context, 1)), 0.5, 1e-12);
  // An outcome the context has not seen backs off, weighted by the concentration.
  EXPECT_LT(d.p(context, 3), base.p(Pair{0}, 3));
  // A context it does not know is the base.
  EXPECT_EQ(d.p(Pair{99}, 3), base.p(Pair{0}, 3));

  const double n1 = 6;
  const double n2 = 2;
  for (PYDistribution* distribution : {&base, &d}) {
    const Pair& where = distribution == &base ? Pair{0} : context;
    distribution->accumulate_count(Pair(1, where), std::log(n1));
    distribution->accumulate_count(Pair(2, where), std::log(n2));
  }
  base.accumulate_count(Pair(3, Pair{0}), std::log(2.0));
  base.update_mle();
  // Add one smoothing: (6 + 1) / (10 + 3).
  EXPECT_NEAR(std::exp(base.p(Pair{0}, 1)), 7.0 / 13.0, 1e-12);

  d.update_variational();
  const double beta1 = 7.0 / 10.0;  // of the two outcomes of the context
  const double beta2 = 3.0 / 10.0;
  const double w1 = std::exp(math::digamma(std::log(n1 + alpha * beta1)) - math::digamma(std::log(n1 + n2 + alpha)));
  const double w2 = std::exp(math::digamma(std::log(n2 + alpha * beta2)) - math::digamma(std::log(n1 + n2 + alpha)));
  EXPECT_NEAR(std::exp(d.p(context, 1)), w1 / (w1 + w2), 1e-9);
  EXPECT_NEAR(std::exp(d.p(context, 2)), w2 / (w1 + w2), 1e-9);
  EXPECT_NEAR(d.kl_divergence(context),
              beta1 * std::log(beta1 / (w1 / (w1 + w2))) + beta2 * std::log(beta2 / (w2 / (w1 + w2))), 1e-9);
  EXPECT_EQ(base.kl_divergence(Pair{0}), -1);
}

}  // namespace
