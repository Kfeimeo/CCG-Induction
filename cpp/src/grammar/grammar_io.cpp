// Saving and loading a grammar (the grammar part of a saved model).

#include <string>

#include "ccgi/grammar/grammar.hpp"

namespace ccgi::grammar {

namespace {

// Categories are written with the names of their atoms: the numbers of the
// atoms depend on the order in which a run met them.
void write_category(io::ArchiveWriter& out, const ccg::Category& category, const ccg::Atoms& atoms) {
  out.boolean(category.is_complex());
  if (category.is_complex()) {
    out.integer(static_cast<std::int64_t>(category.direction()));
    write_category(out, category.result(), atoms);
    write_category(out, category.argument(), atoms);
  } else {
    out.text(atoms.name(category.atom()));
  }
  out.boolean(category.modifier);
  out.integer(category.composition_arity);
  out.boolean(category.has_conj);
  out.text(category.feature.valid() ? atoms.name(category.feature) : std::string());
}

ccg::Category read_category(io::ArchiveReader& in, ccg::Atoms& atoms, int depth = 0) {
  if (depth > 1000) {
    throw io::ArchiveError("damaged model: a category without end");
  }
  const auto read = [&]() {
    if (!in.boolean()) {
      return ccg::Category(atoms.intern(in.text()));
    }
    const std::int64_t direction = in.integer();
    if (direction != static_cast<std::int64_t>(ccg::Direction::FW) &&
        direction != static_cast<std::int64_t>(ccg::Direction::BW)) {
      throw io::ArchiveError("damaged model: direction of a category");
    }
    const ccg::Category result = read_category(in, atoms, depth + 1);
    const ccg::Category argument = read_category(in, atoms, depth + 1);
    return ccg::Category::complex(result, argument, static_cast<ccg::Direction>(direction));
  };
  ccg::Category category = read();
  category.modifier = in.boolean();
  category.composition_arity = static_cast<int>(in.integer());
  category.has_conj = in.boolean();
  const std::string feature = in.text();
  category.feature = feature.empty() ? ccg::Atom() : atoms.intern(feature);
  return category;
}

void write_rule(io::ArchiveWriter& out, const Rule& rule) {
  out.integer(rule.a);
  out.integer(rule.b);
  out.integer(rule.c);
  out.integer(static_cast<std::int64_t>(rule.type));
  out.integer(rule.n);
  out.integer(rule.arity);
  out.integer(static_cast<std::int64_t>(rule.head));
}

Rule read_rule(io::ArchiveReader& in) {
  Rule rule;
  rule.a = in.integer();
  rule.b = in.integer();
  rule.c = in.integer();
  const std::int64_t type = in.integer();
  rule.n = static_cast<int>(in.integer());
  rule.arity = static_cast<int>(in.integer());
  const std::int64_t head = in.integer();
  if (type < 0 || type >= kRuleTypeCount || head < 0 ||
      head > static_cast<std::int64_t>(RuleDirection::None) || (rule.n != 1 && rule.n != 2)) {
    throw io::ArchiveError("damaged model: a rule");
  }
  rule.type = static_cast<RuleType>(type);
  rule.head = static_cast<RuleDirection>(head);
  return rule;
}

void write_rules(io::ArchiveWriter& out, const RuleSet& rules) {
  out.size(rules.size());
  for (const Rule& rule : rules) {
    write_rule(out, rule);
  }
}

RuleSet read_rules(io::ArchiveReader& in) {
  RuleSet rules;
  for (std::size_t n = in.size(); n > 0; --n) {
    rules.insert(read_rule(in));
  }
  return rules;
}

void write_checks(io::ArchiveWriter& out, const std::map<Children, Valid>& checks) {
  out.size(checks.size());
  for (const auto& [children, value] : checks) {
    out.integer(children.first);
    out.integer(children.second);
    out.integer(static_cast<std::int64_t>(value));
  }
}

std::map<Children, Valid> read_checks(io::ArchiveReader& in) {
  std::map<Children, Valid> checks;
  for (std::size_t n = in.size(); n > 0; --n) {
    const std::int64_t first = in.integer();
    const std::int64_t second = in.integer();
    const std::int64_t value = in.integer();
    if (value < 0 || value > static_cast<std::int64_t>(Valid::Unused)) {
      throw io::ArchiveError("damaged model: what is known about a rule");
    }
    checks[{first, second}] = static_cast<Valid>(value);
  }
  return checks;
}

void write_lexicon(io::ArchiveWriter& out, const std::map<data::Pos, CategorySet>& lexicon,
                   const data::Tagset& tagset, const ccg::Atoms& atoms) {
  out.size(lexicon.size());
  for (const auto& [tag, categories] : lexicon) {
    out.text(tagset.name(tag));
    out.size(categories.size());
    for (const ccg::Category& category : categories) {
      write_category(out, category, atoms);
    }
  }
}

std::map<data::Pos, CategorySet> read_lexicon(io::ArchiveReader& in, data::Tagset& tagset, ccg::Atoms& atoms) {
  std::map<data::Pos, CategorySet> lexicon;
  for (std::size_t n = in.size(); n > 0; --n) {
    CategorySet& categories = lexicon[tagset.intern(in.text())];
    for (std::size_t m = in.size(); m > 0; --m) {
      categories.insert(read_category(in, atoms));
    }
  }
  return lexicon;
}

}  // namespace

void Grammar::save(io::ArchiveWriter& out) const {
  out.size(categories_.size());
  for (const auto& [id, category] : categories_) {
    out.integer(id);
    write_category(out, category, *atoms_);
  }
  out.size(rules_.size());
  for (const auto& [children, rules] : rules_) {
    out.integer(children.first);
    out.integer(children.second);
    write_rules(out, rules);
  }
  write_checks(out, unary_check_);
  write_checks(out, std::map<Children, Valid>(combination_check_.begin(), combination_check_.end()));
  write_lexicon(out, lex_cats_, *tagset_, *atoms_);
  write_lexicon(out, new_lex_cats_, *tagset_, *atoms_);
  write_rules(out, required_rules);
  out.size(learned_words.size());
  for (const std::int64_t word : learned_words) {
    out.integer(word);
  }
  out.boolean(initialized);
  out.boolean(first_prepare);
  for (const std::int64_t id : {top, s_nt, p_nt, n_nt_, m_nt_, qp_nt_, conj_nt_}) {
    out.integer(id);
  }
}

void Grammar::load(io::ArchiveReader& in) {
  categories_.clear();
  for (std::size_t n = in.size(); n > 0; --n) {
    const std::int64_t id = in.integer();
    categories_.insert_or_assign(id, read_category(in, *atoms_));
  }
  rules_.clear();
  for (std::size_t n = in.size(); n > 0; --n) {
    const std::int64_t first = in.integer();
    const std::int64_t second = in.integer();
    rules_[{first, second}] = read_rules(in);
  }
  unary_check_ = read_checks(in);
  const std::map<Children, Valid> combinations = read_checks(in);
  combination_check_.clear();
  combination_check_.insert(combinations.begin(), combinations.end());
  lex_cats_ = read_lexicon(in, *tagset_, *atoms_);
  new_lex_cats_ = read_lexicon(in, *tagset_, *atoms_);
  required_rules = read_rules(in);
  learned_words.clear();
  for (std::size_t n = in.size(); n > 0; --n) {
    learned_words.insert(in.integer());
  }
  initialized = in.boolean();
  first_prepare = in.boolean();
  for (std::int64_t* id : {&top, &s_nt, &p_nt, &n_nt_, &m_nt_, &qp_nt_, &conj_nt_}) {
    *id = in.integer();
  }
  new_categories_.clear();
}

}  // namespace ccgi::grammar
