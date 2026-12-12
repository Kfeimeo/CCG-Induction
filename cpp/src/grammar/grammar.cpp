#include "ccgi/grammar/grammar.hpp"

#include <string>

#include "ccgi/grammar/induction.hpp"
#include "ccgi/io/text_file.hpp"
#include "ccgi/util/java_text.hpp"

namespace ccgi::grammar {

using ccg::Category;

namespace {

// String.format("%-Ns"): pads to N characters.
void pad(std::string& out, std::string_view text, std::size_t width) {
  out += text;
  std::size_t length = 0;
  for (const char ch : text) {
    length += (static_cast<unsigned char>(ch) & 0xC0) != 0x80 ? 1 : 0;
  }
  if (length < width) {
    out.append(width - length, ' ');
  }
}

// Auxiliaries: (S|N)|(S|N) and (S|NP)|(S|NP).
bool aux(const Category& cat) {
  return cat.arg() != nullptr && *cat.arg() == cat.result() && cat.arg()->arg() != nullptr &&
         (ccg::is_n(cat.arg()->arg()) || ccg::is_np(cat.arg()->arg())) && ccg::is_s(cat.arg()->res());
}

}  // namespace

Grammar::Grammar(const config::Configuration& configuration, data::Tagset& tagset, data::WordTable& words,
                 util::Logger* logger)
    : configuration_(&configuration),
      tagset_(&tagset),
      words_(&words),
      logger_(logger),
      atoms_(std::make_shared<ccg::Atoms>()) {}

std::int64_t Grammar::lex(std::string_view word) {
  const std::int64_t id = words_->lex(word);
  if (const auto it = categories_.find(id); it != categories_.end()) {
    throw GrammarError("Hash Conflict\t" + std::string(word) + "\t" + to_string(it->second));
  }
  return id;
}

std::int64_t Grammar::nt(const Category& category) {
  const std::int64_t id = category.id();
  if (const auto it = categories_.find(id); it != categories_.end()) {
    if (!(it->second == category)) {
      throw GrammarError("Hash Conflict: " + to_string(it->second) + "\t" + to_string(category) + "\t" +
                         std::to_string(id));
    }
    return id;
  }
  if (words_->contains(id)) {
    throw GrammarError("Hash Conflict\t" + to_string(category) + "\t" + words_->word(id));
  }
  categories_.emplace(id, category);
  if (track_categories_) {
    new_categories_.push_back(id);
  }
  return id;
}

void Grammar::adopt_categories(Grammar& local) {
  for (const std::int64_t id : local.new_categories_) {
    categories_.insert_or_assign(id, local.categories_.at(id));
  }
  local.new_categories_.clear();
}

std::int64_t Grammar::nt_recursively(const Category& category) {
  if (category.arg() != nullptr) {
    nt_recursively(*category.arg());
    nt_recursively(*category.res());
  }
  return nt(category);
}

const Category* Grammar::find_category(std::int64_t id) const {
  const auto it = categories_.find(id);
  return it == categories_.end() ? nullptr : &it->second;
}

const Category& Grammar::category(std::int64_t id) const {
  if (const Category* found = find_category(id)) {
    return *found;
  }
  throw GrammarError("unknown category id " + std::to_string(id));
}

std::string Grammar::pretty(std::int64_t id) const {
  if (words_->contains(id)) {
    return words_->word(id);
  }
  const Category* found = find_category(id);
  return found == nullptr ? "null" : to_string(*found);
}

const std::vector<std::string>* Grammar::manual_categories(const data::LexicalToken& token) const {
  const auto& lexicon = configuration_->manual_lexicon;
  if (lexicon.empty()) {
    return nullptr;
  }
  const auto entry = lexicon.find(util::java_to_lower(words_->word(token.raw_word())));
  return entry == lexicon.end() ? nullptr : &entry->second;
}

std::optional<CategorySet> Grammar::manual_category_set(const data::LexicalToken& token) const {
  const std::vector<std::string>* names = manual_categories(token);
  if (names == nullptr) {
    return std::nullopt;
  }
  CategorySet categories;
  for (const std::string& name : *names) {
    std::optional<Category> category = ccg::parse_category(name, *atoms_);
    if (!category) {
      throw GrammarError("manual lexicon: no category " + name);
    }
    categories.insert(std::move(*category));
  }
  return categories;
}

std::int64_t Grammar::manual_terminal(const data::LexicalToken& token) {
  return lex("__manual_word__" + util::java_to_lower(words_->word(token.raw_word())));
}

const RuleSet& Grammar::rules(Children children) const {
  static const RuleSet empty;
  const auto it = rules_.find(children);
  return it == rules_.end() ? empty : it->second;
}

std::optional<Rule> Grammar::create_rule(std::int64_t parent, std::int64_t child, RuleType type) {
  if (type == RuleType::TYPE_TOP) {
    const Category& cat = category(child);
    if (cat.direction() == ccg::Direction::None && !ccg::top_can_generate(cat.atom())) {
      return std::nullopt;
    }
  }
  const Rule rule = Rule::unary(parent, child, type);
  rules_[{child, -1}].insert(rule);
  unary_check_.try_emplace({parent, child}, Valid::Unused);
  return rule;
}

Rule Grammar::create_supervised_rule(std::int64_t parent, std::int64_t child, RuleType type) {
  const Rule rule = Rule::unary(parent, child, type);
  rules_[{child, -1}].insert(rule);
  unary_check_[{parent, child}] = Valid::Unused;
  return rule;
}

Rule Grammar::create_rule(std::int64_t parent, std::int64_t left, std::int64_t right, RuleType type,
                          RuleDirection head, int arity) {
  const Rule rule = Rule::binary(parent, left, right, type, arity, head);
  rules_[{left, right}].insert(rule);
  return rule;
}

Rule Grammar::create_rule(Category ac, const Category& bc, const Category& cc, RuleType type, int arity) {
  RuleDirection head = RuleDirection::None;
  switch (type) {
    case RuleType::FW_APPLY:
      if (bc.modifier || aux(bc)) {
        head = RuleDirection::Right;
        ac.modifier = cc.modifier;
      } else {
        head = RuleDirection::Left;
        ac.modifier = bc.result().modifier;
      }
      break;
    case RuleType::FW_COMPOSE:
    case RuleType::FW_2_COMPOSE:
    case RuleType::FW_3_COMPOSE:
    case RuleType::FW_4_COMPOSE:
    case RuleType::FW_5_COMPOSE:
    case RuleType::FW_XCOMPOSE:
      ac.modifier = bc.modifier && cc.modifier;
      head = bc.modifier ? RuleDirection::Right : RuleDirection::Left;
      break;
    case RuleType::BW_CONJOIN:
      ac.modifier = bc.modifier && cc.modifier;
      head = RuleDirection::Left;
      break;
    case RuleType::BW_PUNCT:
      ac.modifier = bc.modifier;
      head = RuleDirection::Left;
      break;
    case RuleType::BW_APPLY:
      if (cc.modifier || aux(cc)) {
        head = RuleDirection::Left;
        ac.modifier = bc.modifier;
      } else {
        head = RuleDirection::Right;
        ac.modifier = cc.result().modifier;
      }
      break;
    case RuleType::BW_COMPOSE:
    case RuleType::BW_2_COMPOSE:
    case RuleType::BW_3_COMPOSE:
    case RuleType::BW_4_COMPOSE:
    case RuleType::BW_5_COMPOSE:
    case RuleType::BW_XCOMPOSE:
      ac.modifier = bc.modifier && cc.modifier;
      head = cc.modifier ? RuleDirection::Left : RuleDirection::Right;
      break;
    case RuleType::FW_CONJOIN:
    case RuleType::FW_PUNCT:
      ac.modifier = cc.modifier;
      head = RuleDirection::Right;
      break;
    case RuleType::FW_TYPECHANGE:
      head = RuleDirection::Right;
      break;
    case RuleType::BW_TYPECHANGE:
    case RuleType::FW_SUBSTITUTION:
      head = RuleDirection::Left;
      break;
    default:
      throw ParseFailure("Invalid: " + std::string(grammar::to_string(type)));
  }
  const std::int64_t a = nt(ac);
  const std::int64_t b = nt(bc);
  const std::int64_t c = nt(cc);
  return create_rule(a, b, c, type, head, arity);
}

std::optional<Rule> Grammar::get_rule(std::int64_t parent, std::int64_t child, RuleType type, bool create) {
  const Rule rule = Rule::unary(parent, child, type);
  if (rules(child).contains(rule)) {
    return rule;
  }
  if (create) {
    return create_rule(parent, child, type);
  }
  return std::nullopt;
}

Valid Grammar::unary_check(std::int64_t parent, std::int64_t child) const {
  const auto it = unary_check_.find({parent, child});
  return it == unary_check_.end() ? Valid::Unknown : it->second;
}

Valid Grammar::combination(std::int64_t left, std::int64_t right) const {
  const auto it = combination_check_.find({left, right});
  return it == combination_check_.end() ? Valid::Unknown : it->second;
}

void Grammar::add_combination(const Rule& rule, Valid value) {
  rules_[{rule.b, rule.c}].insert(rule);
  combination_check_[{rule.b, rule.c}] = value;
}

void Grammar::init() {
  for (const data::Pos tag : tagset_->tags()) {
    lex_cats_[tag] = {};
    new_lex_cats_[tag] = {};
  }
  top = nt(Category(ccg::atom::TOP));
  const Category n(ccg::atom::N);
  const Category s(ccg::atom::S);
  const Category p(ccg::atom::PP);
  n_nt_ = nt(n);
  s_nt = nt(s);
  p_nt = nt(p);
  m_nt_ = nt(Category(ccg::atom::M));
  qp_nt_ = nt(Category(ccg::atom::QP));
  conj_nt_ = nt(Category(ccg::atom::conj));

  const Category np(ccg::atom::NP);
  if (configuration_->english_np_seeds) {
    create_rule(top, nt(np), RuleType::TYPE_TOP);
    create_rule(top, nt(s.backward(np)), RuleType::TYPE_TOP);
    create_rule(top, nt(s.forward(np)), RuleType::TYPE_TOP);
    for (const data::Pos tag : tagset_->tags()) {
      const std::string name = tagset_->name(tag);
      if (name == "PRP" || name == "NNP" || name == "NNPS") {
        create_rule(nt(np), lex(name), RuleType::PRODUCTION);
      } else if (name == "DT") {
        create_rule(nt(np.forward(n)), lex(name), RuleType::PRODUCTION);
      }
    }
  }
  if (configuration_->english_pp_seeds) {
    const Category& complement = configuration_->english_np_seeds ? np : n;
    for (const data::Pos tag : tagset_->tags()) {
      if (tagset_->name(tag) == "IN") {
        create_rule(p_nt, lex("IN"), RuleType::PRODUCTION);
        create_rule(nt(p.forward(complement)), lex("IN"), RuleType::PRODUCTION);
      }
    }
  }

  // Prior knowledge: the tag classes of the tag set.
  const auto seed = [this](const std::vector<data::Pos>& tags, std::int64_t category) {
    for (const data::Pos tag : tags) {
      create_rule(category, lex(tagset_->name(tag)), RuleType::PRODUCTION);
    }
  };
  seed(tagset_->nouns(), n_nt_);
  seed(tagset_->quantifier_phrases(), qp_nt_);
  seed(tagset_->measures(), m_nt_);
  seed(tagset_->verbs(), s_nt);
  seed(tagset_->prepositions(), p_nt);
  seed(tagset_->conjunctions(), conj_nt_);
  for (const data::Pos tag : tagset_->punctuation()) {
    punctuation_tag(tagset_->name(tag));
  }

  create_rule(top, n_nt_, RuleType::TYPE_TOP);
  create_rule(top, s_nt, RuleType::TYPE_TOP);
  create_rule(top, nt(s.forward(n)), RuleType::TYPE_TOP);
  create_rule(top, nt(s.backward(n)), RuleType::TYPE_TOP);

  for (const auto& [children, set] : rules_) {
    for (const Rule& rule : set) {
      unary_check_[{rule.a, rule.b}] = Valid::Unused;
    }
  }
  initialized = true;
}

void Grammar::incorporate_new_rules() {
  int count = 0;
  CategorySet lexical_categories;
  for (const data::Pos tag : tagset_->tags()) {
    const std::int64_t tag_id = lex(tagset_->name(tag));
    const auto fresh = new_lex_cats_.find(tag);
    if (fresh == new_lex_cats_.end()) {  // a punctuation mark that became a tag after init()
      new_lex_cats_[tag] = {};
      lex_cats_[tag] = {};
      continue;
    }
    for (const Category& c : fresh->second) {
      lexical_categories.insert(c);
      if (tagset_->is_punctuation(tag) || valid_category(*configuration_, c)) {
        create_supervised_rule(nt(c), tag_id, RuleType::PRODUCTION);
        lex_cats_[tag].insert(c);
        ++count;
      }
    }
    fresh->second.clear();
  }
  create_type_raised_categories(lexical_categories);
  if (count == 0) {
    throw GrammarError("We didn't induce any new categories in this round.");
  }
  if (logger_ != nullptr) {
    logger_->logln("\rInduced Rules:", std::to_string(count));
  }
}

void Grammar::create_type_raised_categories(const CategorySet& lexical_categories) {
  if (!configuration_->type_raising) {
    return;
  }
  const Category n(ccg::atom::N);
  const Category s(ccg::atom::S);
  const std::int64_t n_id = nt(n);
  // N -> S/(S\N)
  if (lexical_categories.contains(s.backward(n))) {
    create_rule(nt(s.forward(s.backward(n))), n_id, RuleType::FW_TYPERAISE);
  }
  // N -> S\(S/N)
  if (lexical_categories.contains(s.forward(n))) {
    create_rule(nt(s.backward(s.forward(n))), n_id, RuleType::BW_TYPERAISE);
  }
}

void Grammar::merge(const Grammar& local) {
  required_rules.insert(local.required_rules.begin(), local.required_rules.end());
  for (const auto& [id, cat] : local.categories_) {
    categories_.insert_or_assign(id, cat);
  }
  for (const auto& [tag, cats] : local.lex_cats_) {
    lex_cats_[tag].insert(cats.begin(), cats.end());
  }
  for (const auto& [tag, cats] : local.new_lex_cats_) {
    new_lex_cats_[tag].insert(cats.begin(), cats.end());
  }
  for (const auto& [pair, value] : local.unary_check_) {
    unary_check_[pair] = stronger(value, unary_check(pair.first, pair.second));
  }
  for (const auto& [pair, value] : local.combination_check_) {
    combination_check_[pair] = stronger(value, combination(pair.first, pair.second));
  }
  for (const auto& [children, set] : local.rules_) {
    rules_.insert_or_assign(children, set);
  }
}

std::string Grammar::rule_to_string(const Rule& rule) const {
  std::string out = rule.is_binary() ? "#BINARY#  " : "#UNARY#  ";
  pad(out, grammar::to_string(rule.type), 15);
  out += ' ';
  pad(out, pretty(rule.a), 20);
  out += " -> ";
  pad(out, pretty(rule.b), 20);
  if (rule.is_binary()) {
    out += ' ';
    pad(out, pretty(rule.c), 20);
    out += ' ';
    pad(out, std::to_string(rule.arity), 5);
    out += ' ';
    pad(out, grammar::to_string(rule.head), 5);
  }
  return out;
}

void Grammar::print(std::string_view file_name) const {
  if (!configuration_->print_models_verbose) {
    return;
  }
  io::TextWriter writer(std::filesystem::path(configuration_->folder) / file_name);
  for (const auto& [children, set] : rules_) {
    for (const Rule& rule : set) {
      writer.write(required_rules.contains(rule) ? "+    " : "-    ");
      writer.write(rule_to_string(rule));
      writer.write("\n");
    }
  }
  writer.close();
}

void Grammar::punctuation_tag(std::string_view tag) {
  const ccg::Atom mark = atoms_->intern(tag);
  create_rule(nt(Category(mark)), lex(tag), RuleType::PRODUCTION);
  atoms_->add_punctuation(mark);
}

std::int64_t Grammar::supertag(std::string_view category, bool is_tag) {
  if (is_tag) {  // a primitive such as a punctuation mark
    return nt(Category(atoms_->intern(category)));
  }
  const std::optional<Category> parsed = parse(category);
  if (!parsed) {
    throw GrammarError("unreadable category: " + std::string(category));
  }
  return nt(*parsed);
}

}  // namespace ccgi::grammar
