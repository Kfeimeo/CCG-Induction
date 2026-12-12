#include "ccgi/grammar/induction.hpp"

#include "ccgi/util/java_text.hpp"

#include <algorithm>
#include <map>
#include <utility>
#include <vector>

namespace ccgi::grammar {

using ccg::Category;
using ccg::Direction;
using config::Configuration;

namespace {

// Conjunctions and punctuation are handled by dedicated rules, not by induction.
bool use_cfg(const Grammar& grammar, const Category& cat) {
  return cat.direction() == Direction::None && (ccg::is_conj(cat) || grammar.atoms().is_punctuation(cat.atom()));
}

// A pair of adjacent tags takes part in induction unless the right one is a
// conjunction, or the left one is and is not sentence initial.
bool allows_pair(const data::Tagset& tagset, data::Pos left, data::Pos right, int left_index) {
  return !tagset.is_conjunction(right) && (!tagset.is_conjunction(left) || left_index == 0);
}

// The tag on the right of `left` gets categories that take or modify it.
void extend_left(const Grammar& grammar, const Category& left, data::Pos right_tag, const CategorySet& current,
                 CategorySet& out) {
  const Configuration& c = grammar.configuration();
  if (current.empty()) {
    left_modify(c, out, left);
  } else if (!use_cfg(grammar, left)) {
    const bool conjunction = grammar.tagset().is_conjunction(right_tag);
    for (const Category& own : current) {
      if (use_cfg(grammar, own) && !conjunction) {
        continue;
      }
      if (!conjunction) {
        left_arg(c, out, left, own);
      }
      left_modify(c, out, left);
    }
  }
}

// The tag on the left of `right` gets categories that take or modify it.
void extend_right(const Grammar& grammar, data::Pos left_tag, const Category& right, const CategorySet& current,
                  CategorySet& out) {
  const Configuration& c = grammar.configuration();
  if (current.empty()) {
    right_modify(c, out, right);
  } else if (!use_cfg(grammar, right)) {
    const bool conjunction = grammar.tagset().is_conjunction(left_tag);
    for (const Category& own : current) {
      if (use_cfg(grammar, own) && !conjunction) {
        continue;
      }
      if (!conjunction) {
        right_arg(c, out, own, right);
      }
      right_modify(c, out, right);
    }
  }
}

const CategorySet& lexicon(const Grammar& grammar, data::Pos tag) {
  const auto it = grammar.lex_cats().find(tag);
  if (it == grammar.lex_cats().end()) {
    throw GrammarError("no lexicon entry for tag " + grammar.tagset().name(tag));
  }
  return it->second;
}

CategorySet induce_token(const Grammar& grammar, data::Pos tag, const CategorySet& seeds,
                         const CategorySet* left_seeds, const CategorySet* right_seeds, int rounds) {
  // Neighbours keep their seed categories even when they have the same tag.
  CategorySet local = seeds;
  for (int round = 0; round < rounds; ++round) {
    CategorySet added;
    if (left_seeds != nullptr) {
      for (const Category& neighbour : *left_seeds) {
        if (!use_cfg(grammar, neighbour)) {
          extend_left(grammar, neighbour, tag, local, added);
        }
      }
    }
    if (right_seeds != nullptr) {
      for (const Category& neighbour : *right_seeds) {
        if (!use_cfg(grammar, neighbour)) {
          extend_right(grammar, tag, neighbour, local, added);
        }
      }
    }
    bool grew = false;
    for (const Category& cat : added) {
      if (valid_category(grammar.configuration(), cat)) {
        grew = local.insert(cat).second || grew;
      }
    }
    if (!grew) {
      break;
    }
  }
  for (const Category& seed : seeds) {
    local.erase(seed);
  }
  return local;
}

}  // namespace

bool ok_argument(const Configuration& c, const Category& base, const Category& argument) {
  // Arguments cannot have [conj]
  if (argument.has_conj) {
    return false;
  }
  // The arity is capped
  if (base.arity() >= c.max_arity) {
    return false;
  }
  // No X|X where X is a modifier or atomic
  if ((base.modifier || ccg::is_atomic(base)) && base == argument) {
    return false;
  }
  // N takes no arguments
  if (ccg::is_n(base) || ccg::is_np(base)) {
    return false;
  }
  // conj is never an argument
  if (ccg::is_conj(argument)) {
    return false;
  }
  // Atomic categories take atomic arguments
  if (ccg::is_atomic(base) && !ccg::is_atomic(argument)) {
    return false;
  }
  // At most one complex argument
  if (!ccg::is_atomic(argument) && !ccg::is_atomic(base.arg())) {
    return false;
  }
  // Categories that contain modifiers have their own arity limit
  if (contains_modifier(base) && base.arity() == c.max_mod_arity) {
    return false;
  }
  // X|X must be a modifier unless it is (S|N)|(S|N): only add X to X|Y when Y is atomic
  if (argument == base && base.arg() != nullptr && !ccg::is_atomic(base.arg())) {
    return false;
  }
  if (!c.complex_args) {
    return ccg::is_atomic(argument);
  }
  if (ccg::is_atomic(argument)) {
    return true;
  }
  // Modifiers are not arguments
  if (argument.modifier) {
    return false;
  }
  // The only complex arguments are S|N and S|NP
  return argument.direction() != Direction::None && (ccg::is_n(argument.arg()) || ccg::is_np(argument.arg())) &&
         ccg::is_s(argument.res());
}

bool sentential(const Category& category) {
  return ccg::is_s(category) || (category.res() != nullptr && sentential(*category.res()));
}

bool sentential_argument(const Category& category) {
  return !category.modifier && ((category.arg() != nullptr && sentential(*category.arg())) ||
                                (category.res() != nullptr && sentential_argument(*category.res())));
}

bool contains_modifier(const Category& category) {
  if (category.modifier) {
    return true;
  }
  if (ccg::is_atomic(category)) {
    return false;
  }
  return contains_modifier(category.result()) || contains_modifier(category.argument());
}

bool valid_category(const Configuration& c, const Category& category) {
  const bool has_modifier = contains_modifier(category);
  if (has_modifier && category.arity() > c.max_mod_arity) {
    return false;
  }
  return has_modifier || category.arity() <= c.max_arity;
}

void right_modify(const Configuration& c, CategorySet& out, const Category& right) {
  // x/x for x atomic or itself y|y
  if (right.arity() < c.max_mod_arity &&
      (ccg::is_atomic(right) || (right.arg() != nullptr && *right.arg() == *right.res()))) {
    Category modifier = right.forward(right);
    modifier.modifier = true;
    out.insert(std::move(modifier));
  }
}

void left_modify(const Configuration& c, CategorySet& out, const Category& left) {
  // x\x for x atomic or itself y|y, but not conj\conj
  if (left.arity() < c.max_mod_arity &&
      (ccg::is_atomic(left) || (left.arg() != nullptr && *left.arg() == *left.res())) &&
      (left.direction() != Direction::None || !ccg::is_conj(left))) {
    Category modifier = left.backward(left);
    modifier.modifier = true;
    out.insert(std::move(modifier));
  }
}

void right_arg(const Configuration& c, CategorySet& out, const Category& left, const Category& right) {
  if (ok_argument(c, left, right)) {
    out.insert(left.forward(right));
  }
}

void left_arg(const Configuration& c, CategorySet& out, const Category& left, const Category& right) {
  if (!ok_argument(c, right, left)) {
    return;
  }
  // \Y may be added to any modifier except Y/Y: (N/N)\N would duplicate (N\N)/N
  if (right.modifier && right.direction() == Direction::FW && left == right.argument()) {
    if (c.allow_xbxbx) {
      out.insert(right.backward(left));
    }
    return;
  }
  // No \Y on X/Z with Y and Z atomic: (S/N)\N would duplicate (S\N)/N
  if (ccg::is_atomic(left) && !right.modifier && ccg::is_atomic(right.arg()) &&
      right.direction() == Direction::FW) {
    return;
  }
  out.insert(right.backward(left));
}

void collect_seeds(Grammar& grammar) {
  const data::Tagset& tagset = grammar.tagset();
  for (const data::Pos tag : tagset.tags()) {
    if (tagset.is_punctuation(tag)) {
      continue;
    }
    CategorySet& cats = grammar.lex_cats()[tag];
    cats.clear();
    grammar.new_lex_cats()[tag].clear();
    // What survived of this tag's productions
    for (const Rule& rule : grammar.rules(grammar.lex(tagset.name(tag)))) {
      if (!grammar.configuration().induce_valid_only || grammar.first_prepare ||
          grammar.unary_check(rule.a, rule.b) == Valid::Valid || rule.a == grammar.s_nt) {
        cats.insert(grammar.category(rule.a));
      }
    }
  }
}

void induce_from_tags(Grammar& grammar, const data::Sentence& sentence, const std::set<data::Pos>& tags_to_induce) {
  const data::Tagset& tagset = grammar.tagset();
  const config::TagType tag_type = grammar.configuration().tag_type;
  for (int i = 0; i + 1 < sentence.length_no_punct(); ++i) {
    const data::Pos current = sentence.get_no_punct(i).tag(tag_type);
    const data::Pos next = sentence.get_no_punct(i + 1).tag(tag_type);
    if (!allows_pair(tagset, current, next, i)) {
      continue;
    }
    const data::LexicalToken& current_token = sentence.get_no_punct(i);
    const data::LexicalToken& next_token = sentence.get_no_punct(i + 1);
    if (tags_to_induce.contains(current) && !tagset.is_punctuation(current) &&
        grammar.manual_categories(current_token) == nullptr) {
      const CategorySet& own = lexicon(grammar, current);
      CategorySet& out = grammar.new_lex_cats()[current];
      const std::optional<CategorySet> fixed = grammar.manual_category_set(next_token);
      for (const Category& right : fixed ? *fixed : lexicon(grammar, next)) {
        if (!use_cfg(grammar, right)) {
          extend_right(grammar, current, right, own, out);
        }
      }
    }
    if (tags_to_induce.contains(next) && !tagset.is_punctuation(next) &&
        grammar.manual_categories(next_token) == nullptr) {
      const CategorySet& own = lexicon(grammar, next);
      CategorySet& out = grammar.new_lex_cats()[next];
      const bool conjunction = tagset.is_conjunction(next);
      const std::optional<CategorySet> fixed = grammar.manual_category_set(current_token);
      for (const Category& left : fixed ? *fixed : lexicon(grammar, current)) {
        if (!use_cfg(grammar, left) || conjunction) {
          extend_left(grammar, left, next, own, out);
        }
      }
    }
  }
}

void induce_one_token_at_a_time(Grammar& grammar, data::Sentences& sentences,
                                const std::set<data::Pos>& protected_tags, int rounds) {
  collect_seeds(grammar);
  const data::Tagset& tagset = grammar.tagset();
  const config::TagType tag_type = grammar.configuration().tag_type;
  struct Reset {
    data::Sentences& sentences;
    ~Reset() { sentences.reset_index(); }
  } reset{sentences};
  while (const data::Sentence* sentence = sentences.next()) {
    const int length = sentence->length_no_punct();
    for (int i = 0; i < length; ++i) {
      const data::Pos tag = sentence->get_no_punct(i).tag(tag_type);
      if (tagset.is_punctuation(tag) || protected_tags.contains(tag) ||
          grammar.manual_categories(sentence->get_no_punct(i)) != nullptr) {
        continue;
      }
      // A neighbour with manual categories shows these, not those of its tag.
      std::optional<CategorySet> left_fixed;
      std::optional<CategorySet> right_fixed;
      const CategorySet* left_seeds = nullptr;
      if (i > 0) {
        const data::Pos left = sentence->get_no_punct(i - 1).tag(tag_type);
        if (allows_pair(tagset, left, tag, i - 1)) {
          left_fixed = grammar.manual_category_set(sentence->get_no_punct(i - 1));
          left_seeds = left_fixed ? &*left_fixed : &lexicon(grammar, left);
        }
      }
      const CategorySet* right_seeds = nullptr;
      if (i + 1 < length) {
        const data::Pos right = sentence->get_no_punct(i + 1).tag(tag_type);
        if (allows_pair(tagset, tag, right, i)) {
          right_fixed = grammar.manual_category_set(sentence->get_no_punct(i + 1));
          right_seeds = right_fixed ? &*right_fixed : &lexicon(grammar, right);
        }
      }
      CategorySet induced = induce_token(grammar, tag, lexicon(grammar, tag), left_seeds, right_seeds, rounds);
      grammar.new_lex_cats()[tag].merge(induced);
    }
  }
}

namespace {

void add_words_to_known(Grammar& grammar, const std::map<std::int64_t, int>& frequency, double threshold,
                        std::string_view type, std::string* vocabulary) {
  std::string unused;
  std::string& text = vocabulary != nullptr ? *vocabulary : unused;
  text += "\n--------\t";
  text += type;
  text += "\t----------\n";
  // Most frequent first. The reference leaves the order of equally frequent
  // words to a hash table; here it is the order of their ids.
  std::vector<std::pair<std::int64_t, int>> by_frequency(frequency.begin(), frequency.end());
  std::stable_sort(by_frequency.begin(), by_frequency.end(),
                   [](const auto& a, const auto& b) { return a.second > b.second; });
  if (threshold >= 1) {
    const int k = static_cast<int>(threshold);
    for (const auto& [word, count] : by_frequency) {
      if (count >= k && grammar.learned_words.insert(word).second) {
        util::pad_left(text, std::to_string(count), 4);
        text += ' ';
        util::pad_right(text, grammar.words().word(word), 14);
        text += " \n";
      }
    }
    return;
  }
  if (grammar.configuration().threshold <= 0) {
    return;
  }
  long long total = 0;
  for (const auto& [word, count] : by_frequency) {
    total += count;
  }
  double mass = 0;
  for (const auto& [word, count] : by_frequency) {
    if (grammar.learned_words.contains(word)) {
      mass += static_cast<double>(count) / static_cast<double>(total);
    }
  }
  for (const auto& [word, count] : by_frequency) {
    if (!grammar.learned_words.contains(word)) {
      if (mass >= threshold) {
        return;
      }
      grammar.learned_words.insert(word);
      mass += static_cast<double>(count) / static_cast<double>(total);
      text += "Adding ";
      util::pad_left(text, type, 5);
      text += ": ";
      util::pad_left(text, grammar.words().word(word), 20);
      text += ' ';
      util::pad_left(text, std::to_string(count), 5);
      text += ' ';
      text += util::java_fixed(mass, 5);
      text += '\n';
    }
  }
}

}  // namespace

void learn_frequent_words(Grammar& grammar, data::Sentences& sentences, std::string* vocabulary) {
  const config::Configuration& c = grammar.configuration();
  if (!grammar.learned_words.empty()) {
    return;
  }
  if (c.lex_freq == 0 && c.noun_freq == 0 && c.verb_freq == 0 && c.func_freq == 0) {
    return;  // not lexicalising
  }
  std::map<std::int64_t, int> all;
  std::map<std::int64_t, int> nouns;
  std::map<std::int64_t, int> verbs;
  sentences.reset_index();
  while (const data::Sentence* sentence = sentences.next()) {
    for (int k = 0; k < sentence->length(); ++k) {
      const data::Pos tag = sentence->tag(k);
      const std::int64_t word = sentence->get(k).word();
      if (c.lex_freq != 0) {
        ++all[word];
      }
      if (c.noun_freq != 0 && grammar.tagset().is_noun(tag)) {
        ++nouns[word];
      }
      if (c.verb_freq != 0 && grammar.tagset().is_verb(tag)) {
        ++verbs[word];
      }
    }
  }
  add_words_to_known(grammar, all, c.lex_freq, "word", vocabulary);
  add_words_to_known(grammar, nouns, c.noun_freq, "noun", vocabulary);
  add_words_to_known(grammar, verbs, c.verb_freq, "verb", vocabulary);
  sentences.reset_index();
}

}  // namespace ccgi::grammar
