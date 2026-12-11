#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <set>
#include <vector>

#include "ccgi/cuda/inside_outside.hpp"
#include "ccgi/math/log.hpp"
#include "ccgi/models/hdp_argument_model.hpp"
#include "model_corpus.hpp"
#ifdef CCGI_TEST_FAKE_CUDA
#include "fake_cuda_io.hpp"
#endif

namespace {

using namespace ccgi;
using test::Corpus;
namespace lg = math::log;

// A corpus with a model that is ready for expectation maximisation.
template <typename Model>
struct Ready {
  Corpus corpus;
  std::unique_ptr<Model> model;
  util::ThreadPool pool;

  explicit Ready(const std::string& name, int threads = 1, bool uniform_prior = false)
      : corpus(name), pool(threads) {
    corpus.configuration.uniform_prior = uniform_prior;
    model = std::make_unique<Model>(corpus.grammar);
    corpus.induce();
    corpus.parse(*model);
    model->prior_counts.prior_counts();
    model->init();
  }
  cuda::ForestBatch encode() { return cuda::encode(corpus.charts, 0, corpus.charts.size(), *model, pool); }
};

// Every way of building an item that can be reached from the root.
template <typename Visit>
void each_edge(const parser::Chart& chart, const Visit& visit) {
  std::vector<const parser::ChartItem*> todo{chart.top};
  std::set<const parser::ChartItem*> seen{chart.top};
  while (!todo.empty()) {
    const parser::ChartItem* item = todo.back();
    todo.pop_back();
    for (const parser::BackPointer& bp : item->children) {
      visit(*item, bp);
      for (const parser::ChartItem* child : {bp.left, bp.right}) {
        if (child != nullptr && seen.insert(child).second) {
          todo.push_back(child);
        }
      }
    }
  }
}

template <typename Model>
void expect_factors_multiply_to_prob(Ready<Model>& ready) {
  int edges = 0;
  for (const auto& chart : ready.corpus.charts) {
    each_edge(*chart, [&](const parser::ChartItem& parent, const parser::BackPointer& bp) {
      const models::ArgumentModel::Factors factors = ready.model->factors(*chart, parent, bp);
      double product = factors.fixed;
      for (int i = 0; i < factors.size; ++i) {
        const auto& [distribution, pair] = factors.terms[static_cast<std::size_t>(i)];
        product = lg::mul(product, distribution->p(pair));
      }
      EXPECT_NEAR(product, ready.model->prob(*chart, parent, bp), 1e-12);
      edges += 1;
    });
  }
  EXPECT_GT(edges, 20);
}

TEST(ForestBatch, FactorsMultiplyToTheProbability) {
  Ready<models::HDPArgumentModel> hdp("factors_hdp");
  expect_factors_multiply_to_prob(hdp);
  hdp.model->lexicalize();
  expect_factors_multiply_to_prob(hdp);  // tags still
  hdp.model->lexical_transition = false;
  expect_factors_multiply_to_prob(hdp);  // words

  Ready<models::ArgumentModel> plain("factors_plain", 1, true);
  expect_factors_multiply_to_prob(plain);
  // Brackets and entities weigh in as constants.
  plain.corpus.configuration.soft_bracket_constraints = true;
  plain.corpus.configuration.soft_entity_n_constraints = true;
  expect_factors_multiply_to_prob(plain);
}

TEST(ForestBatch, ArraysDescribeTheForests) {
  Ready<models::HDPArgumentModel> ready("arrays");
  const cuda::ForestBatch batch = ready.encode();
  const cuda::ForestTopology& t = batch.topology;
  const auto z = [](int i) { return static_cast<std::size_t>(i); };

  int edges = 0;
  for (const auto& chart : ready.corpus.charts) {
    each_edge(*chart, [&](const parser::ChartItem&, const parser::BackPointer&) { edges += 1; });
  }
  ASSERT_EQ(t.sentences, 4);
  EXPECT_EQ(t.edges, edges);
  EXPECT_EQ(t.edge_parent.size(), z(edges));
  EXPECT_EQ(t.out_edge_offset.size(), z(t.internal_nodes) + 1);
  EXPECT_EQ(t.out_edge_offset.back(), edges);
  EXPECT_EQ(t.in_edge_offset.back(), t.in_edges);
  EXPECT_EQ(t.bottom_level_end.back(), t.internal_nodes);
  EXPECT_EQ(t.top_level_end.back(), t.internal_nodes);
  EXPECT_EQ(t.bottom_level_end[0], 0);  // the words are not internal
  EXPECT_EQ(t.top_level_end[0], 4);     // the roots

  // The level of a node, by its number.
  std::vector<int> bottom(z(t.nodes), 0);
  for (int level = 0; level <= t.max_bottom_level; ++level) {
    for (int u = t.bottom_level_start[z(level)]; u < t.bottom_level_end[z(level)]; ++u) {
      bottom[z(u)] = level;
    }
  }
  std::vector<int> top(z(t.internal_nodes), -1);
  for (int depth = 0; depth <= t.max_top_level; ++depth) {
    for (int i = t.top_level_start[z(depth)]; i < t.top_level_end[z(depth)]; ++i) {
      top[z(t.top_order_nodes[z(i)])] = depth;
    }
  }
  int child_slots = 0;
  for (int e = 0; e < t.edges; ++e) {
    const int parent = t.edge_parent[z(e)];
    ASSERT_LT(parent, t.internal_nodes);
    EXPECT_GE(e, t.out_edge_offset[z(parent)]);
    EXPECT_LT(e, t.out_edge_offset[z(parent) + 1]);
    ASSERT_GE(t.edge_type[z(e)], 0);
    ASSERT_LT(t.edge_type[z(e)], t.edge_types);
    for (const int child : {t.edge_left[z(e)], t.edge_right[z(e)]}) {
      if (child < 0) {
        continue;
      }
      ASSERT_LT(child, t.nodes);
      // Children are scored before, and reached after, their parents.
      EXPECT_LT(bottom[z(child)], bottom[z(parent)]);
      if (child < t.internal_nodes) {
        EXPECT_GT(top[z(child)], top[z(parent)]);
        child_slots += 1;
      }
    }
  }
  EXPECT_EQ(t.in_edges, child_slots);
  for (int u = 0; u < t.internal_nodes; ++u) {
    for (int k = t.in_edge_offset[z(u)]; k < t.in_edge_offset[z(u) + 1]; ++k) {
      const int e = t.in_edge_id[z(k)];
      EXPECT_EQ(t.in_parent[z(k)], t.edge_parent[z(e)]);
      const bool is_left = t.edge_left[z(e)] == u && t.in_sibling[z(k)] == t.edge_right[z(e)];
      const bool is_right = t.edge_right[z(e)] == u && t.in_sibling[z(k)] == t.edge_left[z(e)];
      EXPECT_TRUE(is_left || is_right);
    }
  }
  for (int s = 0; s < t.sentences; ++s) {
    EXPECT_EQ(top[z(t.sent_root_node[z(s)])], 0);
  }

  // Edges share types: far fewer weights than edges go to the device.
  EXPECT_LT(t.edge_types, t.edges);
  EXPECT_EQ(batch.type_fixed_weight.size(), z(t.edge_types));
  EXPECT_EQ(batch.type_count_offset.size(), z(t.edge_types) + 1);
  EXPECT_GT(t.device_bytes(), 0);
}

TEST(ForestBatch, DoesNotDependOnTheThreads) {
  Ready<models::HDPArgumentModel> one("threads_1", 1);
  Ready<models::HDPArgumentModel> three("threads_3", 3);
  const cuda::ForestBatch a = one.encode();
  // Several times: which thread encodes which sentence changes from run to run.
  for (int run = 0; run < 5; ++run) {
    const cuda::ForestBatch b = three.encode();
    EXPECT_EQ(a.topology.edge_type, b.topology.edge_type);
    EXPECT_EQ(a.topology.edge_left, b.topology.edge_left);
    EXPECT_EQ(a.topology.top_order_nodes, b.topology.top_order_nodes);
    EXPECT_EQ(a.topology.in_edge_id, b.topology.in_edge_id);
    EXPECT_EQ(a.parameters, b.parameters);
    EXPECT_EQ(a.type_fixed_weight, b.type_fixed_weight);
    EXPECT_EQ(a.type_parameters, b.type_parameters);
    EXPECT_EQ(a.count_slots, b.count_slots);
    EXPECT_EQ(a.type_count_offset, b.type_count_offset);
    EXPECT_EQ(a.type_count_slots, b.type_count_slots);
  }
}

void expect_same_counts(const models::Model& model, const learning::CountsArray& expected,
                        const learning::CountsArray& actual) {
  for (const learning::Distribution* distribution : model.distributions()) {
    const auto* a = expected.of(*distribution);
    const auto* b = actual.of(*distribution);
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr) << distribution->identifier;
    ASSERT_EQ(a->size(), b->size()) << distribution->identifier;
    for (const auto& [pair, value] : *a) {
      ASSERT_TRUE(b->contains(pair)) << distribution->identifier;
      EXPECT_NEAR(value, b->at(pair), 1e-10) << distribution->identifier;
    }
  }
}

template <typename Model>
void expect_one_pass_like_the_cpu(Ready<Model>& ready, cuda::Backend& backend) {
  learning::CountsArray expected = models::expected_counts(ready.corpus.charts, *ready.model, ready.pool);
  const std::vector<double> ll = ready.model->ll;

  const cuda::ForestBatch batch = ready.encode();
  std::vector<double> weights;
  batch.type_weights(*ready.model, weights);
  std::vector<double> sentence_ll(ready.corpus.charts.size());
  std::vector<double> type_log_counts(weights.size());
  std::array<double, 3> timing{};
  backend.upload(batch.topology)->run(weights, sentence_ll, type_log_counts, timing);
  ASSERT_EQ(ll.size(), sentence_ll.size());
  for (std::size_t s = 0; s < ll.size(); ++s) {
    EXPECT_NEAR(ll[s], sentence_ll[s], 1e-10);
  }
  learning::CountsArray actual;
  for (learning::Distribution* distribution : ready.model->distributions()) {
    actual.add_dist(*distribution);
  }
  batch.add_counts(*ready.model, type_log_counts, actual);
  expect_same_counts(*ready.model, expected, actual);
}

TEST(ReferenceBackend, OnePassGivesTheCountsOfTheCpu) {
  Ready<models::HDPArgumentModel> hdp("pass_hdp", 2);
  expect_one_pass_like_the_cpu(hdp, cuda::reference_backend());
  hdp.model->lexicalize();  // tags are scored, words counted
  expect_one_pass_like_the_cpu(hdp, cuda::reference_backend());
  hdp.model->lexical_transition = false;
  expect_one_pass_like_the_cpu(hdp, cuda::reference_backend());

  Ready<models::ArgumentModel> plain("pass_plain", 1, true);
  expect_one_pass_like_the_cpu(plain, cuda::reference_backend());
  plain.model->lexicalize();
  expect_one_pass_like_the_cpu(plain, cuda::reference_backend());
}

// Expectation maximisation, then the switch to words and again.
template <typename Model>
std::vector<double> train(Ready<Model>& ready, config::IOBackend backend, int chunk = 200) {
  ready.corpus.configuration.io_backend = backend;
  ready.corpus.configuration.cuda_batch_sentences = chunk;
  std::vector<double> likelihoods;
  const auto listener = [&](double ll) { likelihoods.push_back(ll); };
  models::inside_outside(ready.corpus.charts, *ready.model, 1e-5, listener, &ready.pool);
  ready.model->update();
  ready.model->lexicalize();
  models::inside_outside(ready.corpus.charts, *ready.model, 1e-5, listener, &ready.pool);
  ready.model->update();
  return likelihoods;
}

void expect_same_run(const std::vector<double>& expected, const std::vector<double>& actual) {
  ASSERT_GE(expected.size(), 4U);
  ASSERT_EQ(expected.size(), actual.size());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(expected[i], actual[i], 1e-9 * std::abs(expected[i])) << "iteration " << i;
  }
}

TEST(BatchedInsideOutside, TrainsLikeTheCpu) {
  Ready<models::HDPArgumentModel> cpu("em_cpu");
  Ready<models::HDPArgumentModel> batched("em_batched", 3);
  const std::vector<double> expected = train(cpu, config::IOBackend::recursive);
  expect_same_run(expected, train(batched, config::IOBackend::reference));
  EXPECT_FALSE(batched.model->lexical_transition);
  for (std::size_t i = 0; i < cpu.model->distributions().size(); ++i) {
    const auto& a = cpu.model->distributions()[i]->probabilities;
    const auto& b = batched.model->distributions()[i]->probabilities;
    ASSERT_EQ(a.size(), b.size());
    for (const auto& [pair, value] : a) {
      EXPECT_NEAR(value, b.at(pair), 1e-7) << cpu.model->distributions()[i]->identifier;
    }
  }

  // The size of the chunks does not matter.
  Ready<models::HDPArgumentModel> single("em_single");
  expect_same_run(expected, train(single, config::IOBackend::reference, 1));
  Ready<models::HDPArgumentModel> three("em_three", 2);
  expect_same_run(expected, train(three, config::IOBackend::reference, 3));

  Ready<models::ArgumentModel> plain_cpu("em_plain_cpu", 1, true);
  Ready<models::ArgumentModel> plain_batched("em_plain_batched", 1, true);
  expect_same_run(train(plain_cpu, config::IOBackend::recursive), train(plain_batched, config::IOBackend::reference));
}

// The default: the batches of the GPU, computed by the worker threads.
TEST(ThreadedBackend, OnePassGivesTheCountsOfTheCpu) {
  Ready<models::HDPArgumentModel> hdp("threads_pass", 3);
  expect_one_pass_like_the_cpu(hdp, *cuda::threaded_backend(hdp.pool));
  hdp.model->lexicalize();
  expect_one_pass_like_the_cpu(hdp, *cuda::threaded_backend(hdp.pool));

  Ready<models::ArgumentModel> plain("threads_plain", 1, true);
  expect_one_pass_like_the_cpu(plain, *cuda::threaded_backend(plain.pool));
}

TEST(ThreadedBackend, TrainsLikeTheChartWalkWhateverTheThreads) {
  Ready<models::HDPArgumentModel> walk("threads_walk");
  Ready<models::HDPArgumentModel> one("threads_one", 1);
  Ready<models::HDPArgumentModel> three("threads_three", 3);
  const std::vector<double> expected = train(walk, config::IOBackend::recursive);
  const std::vector<double> single = train(one, config::IOBackend::cpu);
  expect_same_run(expected, single);
  EXPECT_EQ(single, train(three, config::IOBackend::cpu));  // to the last bit
  for (std::size_t i = 0; i < one.model->distributions().size(); ++i) {
    EXPECT_EQ(one.model->distributions()[i]->probabilities, three.model->distributions()[i]->probabilities);
  }
}

TEST(BatchedInsideOutside, KeepsTheForestsBetweenCalls) {
  Ready<models::HDPArgumentModel> kept("session_kept", 2);
  Ready<models::HDPArgumentModel> fresh("session_fresh", 2);
  const auto run = [](Ready<models::HDPArgumentModel>& with, cuda::Session* session, cuda::Stats& stats) {
    std::vector<double> likelihoods;
    cuda::inside_outside(with.corpus.charts, *with.model, 1e-5, [&](double ll) { likelihoods.push_back(ll); },
                         with.pool, cuda::reference_backend(), &stats, session);
    with.model->update();
    return likelihoods;
  };
  cuda::Session session;
  cuda::Stats stats;
  cuda::Stats plain;
  EXPECT_EQ(run(kept, &session, stats), run(fresh, nullptr, plain));
  EXPECT_EQ(stats.encodings, 1);
  EXPECT_EQ(run(kept, &session, stats), run(fresh, nullptr, plain));
  EXPECT_EQ(stats.encodings, 0);  // the same charts and the same parameters
  EXPECT_EQ(plain.encodings, 1);
  EXPECT_EQ(stats.sentences, plain.sentences);
  EXPECT_EQ(stats.chunks, plain.chunks);

  kept.model->lexicalize();
  fresh.model->lexicalize();
  EXPECT_EQ(run(kept, &session, stats), run(fresh, nullptr, plain));
  EXPECT_GE(stats.encodings, 1);  // words: the forests no longer fit

  session.reset();
  EXPECT_EQ(run(kept, &session, stats), run(fresh, nullptr, plain));
  EXPECT_GE(stats.encodings, 1);
}

TEST(BatchedInsideOutside, EncodesAgainWhenTheModelTurnsToWords) {
  Ready<models::HDPArgumentModel> ready("stats", 2);
  ready.corpus.configuration.cuda_batch_sentences = 3;
  cuda::Stats stats;
  cuda::inside_outside(ready.corpus.charts, *ready.model, 1e-5, {}, ready.pool, cuda::reference_backend(), &stats);
  EXPECT_EQ(stats.encodings, 1);
  EXPECT_EQ(stats.chunks, 2);
  EXPECT_EQ(stats.resident_chunks, 2);
  EXPECT_EQ(stats.sentences, 4);
  EXPECT_GE(stats.iterations, 2);
  EXPECT_NE(stats.forest_summary().find("sents=4"), std::string::npos);
  EXPECT_NE(stats.timing_summary().find("iterations="), std::string::npos);

  ready.model->update();
  ready.model->lexicalize();
  cuda::inside_outside(ready.corpus.charts, *ready.model, 1e-5, {}, ready.pool, cuda::reference_backend(), &stats);
  EXPECT_EQ(stats.encodings, 2);  // the first update ends the transition
  EXPECT_EQ(stats.chunks, 2);
  EXPECT_EQ(stats.sentences, 4);
}

TEST(BatchedInsideOutside, RefusesWhatItCannotDo) {
  Ready<models::HDPArgumentModel> ready("refuses");
  ready.corpus.configuration.train_k = 2;
  EXPECT_THROW(cuda::inside_outside(ready.corpus.charts, *ready.model, 1e-5, {}, ready.pool,
                                    cuda::reference_backend()),
               std::invalid_argument);
  ready.corpus.configuration.train_k = 1;
  ready.corpus.configuration.viterbi = true;
  EXPECT_THROW(cuda::inside_outside(ready.corpus.charts, *ready.model, 1e-5, {}, ready.pool,
                                    cuda::reference_backend()),
               std::invalid_argument);
}

#ifdef CCGI_TEST_FAKE_CUDA

TEST(CudaBackend, IsMissingFromThisBuild) {
  EXPECT_FALSE(cuda::cuda_compiled());
  EXPECT_THROW(cuda::cuda_backend(), std::runtime_error);
  Ready<models::HDPArgumentModel> ready("missing");
  ready.corpus.configuration.io_backend = config::IOBackend::cuda;
  EXPECT_THROW(models::inside_outside(ready.corpus.charts, *ready.model, 1e-5), std::runtime_error);
}

// The backend on top of cuda_io.h, with that interface served by the CPU.
TEST(CudaBackend, DrivesTheNativeInterface) {
  cuda::Backend& backend = cuda::detail::cuda_io_backend();
  EXPECT_NE(backend.description().find("GPU 0"), std::string::npos);
  EXPECT_EQ(backend.free_memory(), test::fake_cuda_free_bytes);

  Ready<models::HDPArgumentModel> ready("native", 2);
  expect_one_pass_like_the_cpu(ready, backend);
  EXPECT_EQ(test::fake_cuda_live_batches, 0);

  Ready<models::HDPArgumentModel> cpu("native_cpu");
  const std::vector<double> expected = train(cpu, config::IOBackend::recursive);

  const auto run = [&](Ready<models::HDPArgumentModel>& with, cuda::Stats& stats) {
    with.corpus.configuration.cuda_batch_sentences = 2;
    std::vector<double> likelihoods;
    const auto listener = [&](double ll) { likelihoods.push_back(ll); };
    cuda::inside_outside(with.corpus.charts, *with.model, 1e-5, listener, with.pool, backend, &stats);
    with.model->update();
    with.model->lexicalize();
    cuda::inside_outside(with.corpus.charts, *with.model, 1e-5, listener, with.pool, backend, &stats);
    with.model->update();
    return likelihoods;
  };

  // With room on the device the forests stay there ...
  cuda::Stats stats;
  Ready<models::HDPArgumentModel> resident("native_resident");
  int created = test::fake_cuda_created_batches;
  expect_same_run(expected, run(resident, stats));
  EXPECT_EQ(stats.resident_chunks, 2);
  EXPECT_EQ(test::fake_cuda_created_batches - created, 2 + 2 + 2);  // twice for the second call
  EXPECT_EQ(test::fake_cuda_live_batches, 0);
  EXPECT_GT(stats.compute_ms, 0);

  // ... and without, they are sent for every pass.
  test::fake_cuda_free_bytes = 1 << 20;
  Ready<models::HDPArgumentModel> streamed("native_streamed");
  created = test::fake_cuda_created_batches;
  expect_same_run(expected, run(streamed, stats));
  test::fake_cuda_free_bytes = 8LL << 30;
  EXPECT_EQ(stats.resident_chunks, 0);
  EXPECT_GT(test::fake_cuda_created_batches - created, 2 + 2 + 2);
  EXPECT_EQ(test::fake_cuda_live_batches, 0);
}

#endif  // CCGI_TEST_FAKE_CUDA

}  // namespace
