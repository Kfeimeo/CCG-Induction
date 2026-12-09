// Distribution.print: the distributions for people.
#include <algorithm>
#include <cmath>
#include <unordered_map>

#include "ccgi/io/text_file.hpp"
#include "ccgi/learning/distribution.hpp"
#include "ccgi/math/log.hpp"
#include "ccgi/util/java_text.hpp"

namespace ccgi::learning {

namespace lg = math::log;

namespace {

// Largest first; equal values keep their order (Outcomes.sort).
void sort(Outcomes& outcomes) {
  std::vector<std::size_t> order(outcomes.length());
  for (std::size_t i = 0; i < order.size(); ++i) {
    order[i] = i;
  }
  std::stable_sort(order.begin(), order.end(),
                   [&](std::size_t a, std::size_t b) { return outcomes.vals[a] > outcomes.vals[b]; });
  Outcomes sorted;
  for (const std::size_t i : order) {
    sorted.add(outcomes.pairs[i], outcomes.vals[i]);
  }
  outcomes = std::move(sorted);
}

double value_or_zero(const std::map<Pair, double>& map, const Pair& pair) {
  const auto found = map.find(pair);
  return found == map.end() ? lg::kZero : found->second;
}

}  // namespace

void Distribution::print(const std::filesystem::path& folder, std::string_view prefix) {
  if (!initialized) {
    return;
  }
  std::string name;
  if (!prefix.empty()) {
    name += prefix;
    name += '.';
  }
  name += identifier + "." + std::to_string(print_count_);

  // Counts and probabilities of every context, each sorted on its own.
  std::map<Pair, Outcomes> counts_of;
  std::map<Pair, Outcomes> probabilities_of;
  Outcomes conds;
  for (const auto& [context, outcomes] : contexts) {
    Outcomes count;
    Outcomes probability;
    for (const Pair& pair : outcomes) {
      count.add(pair, value_or_zero(counts, pair));
      probability.add(pair, value_or_zero(probabilities, pair));
    }
    sort(count);
    sort(probability);
    conds.add(context, count.sum());
    counts_of.emplace(context, std::move(count));
    probabilities_of.emplace(context, std::move(probability));
  }
  sort(conds);
  const double total = conds.sum();
  const auto share = [&](double value) {
    // Log.div of two zeros is not a number in the reference.
    return value == lg::kZero && total == lg::kZero ? std::nan("") : std::exp(value - total);
  };

  io::TextWriter output(folder / (name + ".gz"));
  std::string line;
  for (std::size_t i = 0; i < conds.length(); ++i) {
    const Pair& context = conds.pairs[i];
    line.clear();
    util::pad_right(line, owner().pretty_cond(context, *this), 19);
    line += ' ';
    line += util::java_fixed(share(conds.vals[i]), 5);
    line += "    ";
    util::pad_left(line, util::java_fixed(conds.vals[i], 3), 10);
    line += '\n';
    const Outcomes& count = counts_of.at(context);
    const Outcomes& probability = probabilities_of.at(context);
    for (std::size_t j = 0; j < count.length(); ++j) {
      line.append(10, ' ');
      util::pad_right(line, owner().pretty_outcome(probability.pairs[j].outcome, *this), 30);
      util::pad_right(line, util::java_fixed(std::exp(probability.vals[j]), 10), 17);
      line.append(10, ' ');
      util::pad_right(line, util::java_fixed(count.vals[j], 9), 17);
      line += '\n';
    }
    line += '\n';
    output.write(line);
  }
  output.close();

  if (identifier.find("p_Tag") != std::string::npos || identifier.find("p_Word") != std::string::npos) {
    // P(category | word) = P(word | category) P(category) / P(word).
    std::unordered_map<std::string, double> p_of_category;
    std::unordered_map<std::string, Pair> context_of;
    std::unordered_map<std::string, std::int64_t> outcome_of;
    std::unordered_map<std::string, double> p_of_word;
    std::unordered_map<std::string, std::vector<Pair>> contexts_of_word;
    std::vector<std::string> words;
    double word_sum = 0;
    for (std::size_t c = 0; c < conds.length(); ++c) {
      const std::string category = owner().pretty_cond(conds.pairs[c], *this);
      context_of[category] = conds.pairs[c];
      p_of_category[category] = share(conds.vals[c]);
      const Outcomes& count = counts_of.at(conds.pairs[c]);
      for (std::size_t i = 0; i < count.length(); ++i) {
        const std::string word = owner().pretty_outcome(count.pairs[i].outcome, *this);
        outcome_of[word] = count.pairs[i].outcome;
        std::vector<Pair>& seen = contexts_of_word[word];
        if (std::find(seen.begin(), seen.end(), conds.pairs[c]) == seen.end()) {
          seen.push_back(conds.pairs[c]);
        }
        const auto [known, fresh] = p_of_word.try_emplace(word, 0.0);
        if (fresh) {
          words.push_back(word);
        }
        known->second += std::exp(count.vals[i]);
        word_sum += std::exp(count.vals[i]);
      }
    }
    std::stable_sort(words.begin(), words.end(),
                     [&](const std::string& a, const std::string& b) { return p_of_word[a] > p_of_word[b]; });

    io::TextWriter lexicon(folder / (name + ".lex.gz"));
    for (const std::string& word : words) {
      const double p_word = p_of_word[word] / word_sum;
      line.clear();
      util::pad_right(line, word, 19);
      line += ' ';
      line += util::java_fixed(p_word, 5);
      line += "   ";
      line += util::java_fixed(p_of_word[word], 5);
      line += '\n';
      Outcomes categories;
      for (const Pair& context : contexts_of_word[word]) {
        const std::string category = owner().pretty_cond(context, *this);
        categories.add(context,
                       std::exp(p(context_of[category], outcome_of[word])) * p_of_category[category] / p_word);
      }
      sort(categories);
      for (std::size_t i = 0; i < categories.length(); ++i) {
        if (categories.vals[i] != 0.0) {
          line += '\t';
          util::pad_right(line, owner().pretty_cond(categories.pairs[i], *this), 40);
          line += "|\t";
          util::pad_right(line, word, 20);
          util::pad_left(line, util::java_fixed(categories.vals[i], 9), 10);
          line += '\n';
        }
      }
      line += '\n';
      lexicon.write(line);
    }
    lexicon.close();
  }
  print_count_ += 1;
}

}  // namespace ccgi::learning
