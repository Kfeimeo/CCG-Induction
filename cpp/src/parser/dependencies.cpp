#include "ccgi/parser/dependencies.hpp"

#include <cstddef>
#include <optional>
#include <string>

namespace ccgi::parser {

using ccg::CatPtr;
using ccg::CCGcat;
using ccg::DepType;
using config::CoNLLDependency;
using grammar::RuleType;

namespace {

// The category as CCGcat reads it: without application-only slashes.
std::string plain_category(std::int64_t category, const grammar::Grammar& grammar) {
  std::string text = grammar.pretty(category);
  for (const std::string_view dotted : {"\\.", "/."}) {
    for (std::size_t at = text.find(dotted); at != std::string::npos; at = text.find(dotted, at + 1)) {
      text.erase(at + 1, 1);
    }
  }
  return text;
}

const CatPtr& required(const CatPtr& cat, const char* what) {
  if (!cat) {
    throw grammar::ParseFailure(what);
  }
  return cat;
}

bool is_coordination(const Tree& tree) {
  return tree.left && tree.right && tree.rule && tree.rule->type == RuleType::BW_CONJOIN;
}

void build(Tree& a, DepType type, const grammar::Grammar& grammar) {
  if (!a.left) {
    return;
  }
  const CoNLLDependency style = grammar.configuration().conll_dependencies;
  const RuleType rule = a.rule.value().type;
  const auto parent = [&] { return plain_category(a.category, grammar); };
  if (!a.right) {
    build(*a.left, type, grammar);
    switch (rule) {
      case RuleType::PRODUCTION:
        a.ccgcat = CCGcat::lex_cat(plain_category(a.left->category, grammar), parent(), a.x);
        break;
      case RuleType::TYPE_CHANGE:
      case RuleType::TYPE_TOP:
        a.ccgcat = CCGcat::type_changing_rule(a.left->ccgcat, parent());
        if (required(a.left->ccgcat, "Null Unary CCGcat")->heads) {
          required(a.ccgcat, "Null Unary CCGcat")->set_heads(a.left->ccgcat->heads);
        }
        break;
      case RuleType::FW_TYPERAISE:
      case RuleType::BW_TYPERAISE:
        a.ccgcat = CCGcat::type_raise_to(a.left->ccgcat, parent());
        required(a.ccgcat, "Null Unary CCGcat")->set_heads(required(a.left->ccgcat, "Null Unary CCGcat")->heads);
        break;
      default:
        throw grammar::ParseFailure("Chart -- Can't handle: " + std::string(grammar::to_string(a.type)));
    }
    required(a.ccgcat, "Null Unary CCGcat");
    return;
  }

  build(*a.left, type, grammar);
  build(*a.right, type, grammar);
  const CatPtr& left = required(a.left->ccgcat, "B's CCGcat is null");
  const CatPtr& right = required(a.right->ccgcat, "C's CCGcat is null");
  switch (rule) {
    case RuleType::FW_APPLY:
      a.ccgcat = CCGcat::apply(left, right);
      break;
    case RuleType::FW_COMPOSE:
    case RuleType::FW_2_COMPOSE:
    case RuleType::FW_3_COMPOSE:
    case RuleType::FW_4_COMPOSE:
    case RuleType::FW_XCOMPOSE:
      a.ccgcat = CCGcat::compose(left, right);
      break;
    case RuleType::FW_TYPECHANGE:
      if (ccg::is_conj(grammar.find_category(a.left->category))) {
        const CatPtr conjoined = required(CCGcat::conjunction(right, left, type, style), "Null CCGcat");
        a.ccgcat = required(CCGcat::type_changing_rule(conjoined, parent()), "Null CCGcat");
        if (conjoined->heads) {
          a.ccgcat->set_heads(conjoined->heads);
        }
        if (conjoined->conj_heads) {
          a.ccgcat->set_conj_heads(conjoined->conj_heads);
        }
      } else {
        a.ccgcat = CCGcat::type_changing_rule(right, parent());
      }
      break;
    case RuleType::FW_PUNCT:
      a.ccgcat = a.category != a.right->category ? CCGcat::type_changing_rule(right, parent())
                                                 : CCGcat::punctuation(right, left);
      break;
    case RuleType::FW_CONJOIN:
      // "X , and Y": the comma joins an X that is already X[conj].
      a.ccgcat = grammar.category(a.right->category).has_conj ? CCGcat::punctuation(right, left)
                                                              : CCGcat::conjunction(right, left, type, style);
      break;
    case RuleType::FW_SUBSTITUTION:
      a.ccgcat = CCGcat::substitute(right, left, type, style);
      break;
    case RuleType::BW_APPLY:
      a.ccgcat = CCGcat::apply(right, left);
      break;
    case RuleType::BW_COMPOSE:
    case RuleType::BW_2_COMPOSE:
    case RuleType::BW_3_COMPOSE:
    case RuleType::BW_4_COMPOSE:
    case RuleType::BW_XCOMPOSE:
      a.ccgcat = CCGcat::compose(right, left);
      break;
    case RuleType::BW_TYPECHANGE:
      a.ccgcat = CCGcat::type_changing_rule(left, parent());
      break;
    case RuleType::BW_PUNCT:
      a.ccgcat = a.category != a.left->category ? CCGcat::type_changing_rule(left, parent())
                                                : CCGcat::punctuation(left, right);
      break;
    case RuleType::BW_CONJOIN:
      a.ccgcat = CCGcat::coordinate(left, right, type, style);
      break;
    default:
      throw grammar::ParseFailure("Chart -- Can't handle: " + std::string(grammar::to_string(a.type)));
  }
  required(a.ccgcat, "Null CCGcat");
  // With the conjunction as head of a coordination, what the coordination
  // depends on must point at the conjunction, not at a conjunct.
  if (type == DepType::CoNLL && style == CoNLLDependency::CC_X1___CC_X2 && a.ccgcat->filled_dependencies) {
    for (const Tree* child : {a.left.get(), a.right.get()}) {
      if (a.head_index == child->head_index && is_coordination(*child)) {
        ccg::DepList& filled = *a.ccgcat->filled_dependencies;
        if (filled.head_index >= child->left->head_index && filled.head_index <= child->right->head_index) {
          if (!a.ccgcat->heads) {
            throw grammar::ParseFailure("Null heads");
          }
          filled.head_index = a.ccgcat->heads->index;
        }
      }
    }
  }
}

// Position in the sentence with punctuation of token `i` of the parsed sentence.
int offset(const data::Sentence& sentence, int i, const grammar::Grammar& grammar) {
  if (!grammar.configuration().ignore_punctuation) {
    return i;
  }
  const config::TagType tag_type = grammar.configuration().tag_type;
  int seen = -1;
  int j = 0;
  for (; j < sentence.length_with_punct(); ++j) {
    if (!grammar.tagset().is_punctuation(sentence.get_with_punct(j).tag(tag_type))) {
      seen += 1;
    }
    if (seen == i) {
      return j;
    }
  }
  return j;
}

using Slots = std::vector<std::optional<data::CoNLLDep>>;

// Punctuation that parsing skipped, after token `i` (-1: at the start), hangs on itself.
void insert_punctuation(Slots& dependencies, const data::Sentence& sentence, int i,
                        const grammar::Grammar& grammar) {
  if (!grammar.configuration().ignore_punctuation) {
    return;
  }
  const config::TagType tag_type = grammar.configuration().tag_type;
  if (i == -1) {
    for (int j = 0; j < sentence.length_with_punct(); ++j) {
      if (!grammar.tagset().is_punctuation(sentence.get_with_punct(j).tag(tag_type))) {
        return;
      }
      dependencies.at(static_cast<std::size_t>(j)) = data::CoNLLDep{j + 1, j + 1, "PUNC"};
    }
  } else if (offset(sentence, i, grammar) + 1 != offset(sentence, i + 1, grammar)) {
    const int end = offset(sentence, i + 1, grammar);
    for (int j = offset(sentence, i, grammar) + 1; j < end; ++j) {
      dependencies.at(static_cast<std::size_t>(j)) = data::CoNLLDep{j + 1, j + 1, "PUNC"};
    }
  }
}

}  // namespace

void feature_structure(Tree& tree, DepType type, const grammar::Grammar& grammar) { build(tree, type, grammar); }

const ccg::DepRelTable& collect_dependencies(Tree& tree, int length) {
  const auto n = static_cast<std::size_t>(length);
  tree.dep_rel.assign(n, std::vector<std::optional<ccg::DepRel>>(n));
  if (tree.left) {
    ccg::copy_dep_rel(tree.dep_rel, collect_dependencies(*tree.left, length));
    if (tree.right) {
      ccg::copy_dep_rel(tree.dep_rel, collect_dependencies(*tree.right, length));
    }
  }
  if (tree.ccgcat) {
    for (ccg::Deps filled = tree.ccgcat->filled_dependencies; filled; filled = filled->next) {
      ccg::add_dependency(tree.dep_rel, *filled);
    }
  }
  return tree.dep_rel;
}

std::vector<data::PargDep> ccg_dependencies(Tree& tree, const data::Sentence& sentence,
                                            const grammar::Grammar& grammar) {
  const ccg::DepRelTable& table = collect_dependencies(tree, sentence.length());
  std::vector<data::PargDep> dependencies;
  for (std::size_t i = 0; i < table.size(); ++i) {
    for (std::size_t j = 0; j < table.size(); ++j) {
      if (const std::optional<ccg::DepRel>& dep = table[i][j]) {
        std::optional<std::string> bounded;
        if (dep->extracted) {
          bounded = dep->bounded ? "<XB>" : "<XU>";
        }
        dependencies.push_back(data::PargDep{dep->cat, dep->slot, offset(sentence, static_cast<int>(i), grammar),
                                             offset(sentence, static_cast<int>(j), grammar), bounded});
      }
    }
  }
  return dependencies;
}

std::vector<data::CoNLLDep> conll_dependencies(Tree& tree, const data::Sentence& sentence,
                                               const grammar::Grammar& grammar) {
  const int length = sentence.length();
  collect_dependencies(tree, length);
  compute_conll_heads(tree, grammar.configuration().conll_dependencies);
  const ccg::DepRelTable& table = tree.dep_rel;
  const int root = tree.head_index;
  const std::string unlabelled = "\t_\t_";

  Slots dependencies(static_cast<std::size_t>(sentence.length_with_punct()));
  const auto slot = [&](int position) -> std::optional<data::CoNLLDep>& {
    return dependencies.at(static_cast<std::size_t>(position));
  };
  for (int i = 0; i < length; ++i) {
    if (i == root) {
      const int index = offset(sentence, i, grammar) + 1;
      slot(index - 1) = data::CoNLLDep{index, 0, "CONLL_ROOT" + unlabelled};
    }
    for (int j = 0; j < length; ++j) {
      const std::optional<ccg::DepRel>& dep = table[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
      if (!dep) {
        continue;
      }
      // A modifier depends on what it modifies, an argument on its functor.
      const int head = dep->modifier ? i : j;
      const int dependent = dep->modifier ? j : i;
      const int index = offset(sentence, dependent, grammar) + 1;
      if (!slot(index - 1)) {
        const std::string label = std::string(dep->modifier ? "CONLL_MOD:" : "CONLL_ARG:") +
                                  dep->cat.value_or("null") + "_" + std::to_string(dep->slot) + unlabelled + "\t" +
                                  (dep->modifier ? "true" : "false");
        slot(index - 1) = data::CoNLLDep{index, offset(sentence, head, grammar) + 1, label};
      }
    }
  }
  insert_punctuation(dependencies, sentence, -1, grammar);
  for (int i = 0; i < sentence.length_with_punct(); ++i) {
    if (!slot(i)) {
      const int words = sentence.length_no_punct();
      const int head = i + 1 == words ? 0 : offset(sentence, words - 1, grammar) + 1;
      slot(i) = data::CoNLLDep{offset(sentence, i, grammar) + 1, head, "X" + unlabelled};
    }
    insert_punctuation(dependencies, sentence, i, grammar);
  }
  insert_punctuation(dependencies, sentence, length, grammar);

  std::vector<data::CoNLLDep> result;
  for (const std::optional<data::CoNLLDep>& dependency : dependencies) {
    result.push_back(dependency.value());
  }
  return result;
}

}  // namespace ccgi::parser
