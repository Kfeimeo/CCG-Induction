#include "ccgi/ccg/category.hpp"

#include <utility>

namespace ccgi::ccg {

std::string_view to_string(Direction direction) noexcept {
  switch (direction) {
    case Direction::FW:
      return "/";
    case Direction::BW:
      return "\\";
    case Direction::None:
      break;
  }
  return "|";
}

Category::Category(Atom atomic) : atom_(atomic) {}

Category::Category(std::shared_ptr<const Category> result, std::shared_ptr<const Category> argument,
                   Direction direction)
    : res_(std::move(result)), arg_(std::move(argument)), direction_(direction), arity_(res_->arity_ + 1) {}

Category Category::complex(const Category& result, const Category& argument, Direction direction) {
  return Category(std::make_shared<const Category>(result), std::make_shared<const Category>(argument), direction);
}

Category Category::forward(const Category& argument) const { return complex(*this, argument, Direction::FW); }
Category Category::backward(const Category& argument) const { return complex(*this, argument, Direction::BW); }

const Category& Category::result() const {
  if (!res_) {
    throw CategoryError("category has no result");
  }
  return *res_;
}

const Category& Category::argument() const {
  if (!arg_) {
    throw CategoryError("category has no argument");
  }
  return *arg_;
}

bool Category::has_feat() const {
  if (!arg_) {
    return feature.valid();
  }
  return feature.valid() || arg_->has_feat() || res_->has_feat();
}

std::string Category::to_string(const Atoms& atoms) const {
  std::string out;
  if (direction_ == Direction::None) {
    out = atoms.name(atom_);
  } else {
    const auto side = [&](const Category& c) {
      if (c.direction_ == Direction::None) {
        out += c.to_string(atoms);
      } else {
        out += '(';
        out += c.to_string(atoms);
        out += ')';
      }
    };
    side(*res_);
    out += ccg::to_string(direction_);
    if (modifier) {
      out += '.';
    }
    side(*arg_);
  }
  if (feature.valid()) {
    out += '[';
    out += atoms.name(feature);
    out += ']';
  }
  if (has_conj) {
    out += "[conj]";
  }
  return out;
}

std::int32_t Category::hash_code() const {
  // Java long arithmetic wraps; unsigned arithmetic gives the same bits.
  std::uint64_t h = 0;
  std::uint64_t mul = 1;
  const auto child = [&](const Category& c) {
    h = 31 * h + 40;  // '('
    h += static_cast<std::uint64_t>(static_cast<std::int64_t>(c.hash_code()));
    h = 31 * h + 41;  // ')'
    ++mul;
  };
  if (res_) {
    child(*res_);
  }
  h += 31 * h + static_cast<std::uint64_t>(direction_);
  if (arg_) {
    child(*arg_);
  }
  if (atom_.valid()) {
    h = 31 * h + static_cast<std::uint64_t>(atom_.id());
  }
  if (feature.valid()) {
    h = 31 * h + 91;  // '['
    h = 31 * h + static_cast<std::uint64_t>(feature.id());
    ++mul;
    h = 31 * h + 93;  // ']'
  }
  h *= has_conj ? 4073u : 1u;
  mul *= has_conj ? 6451u : 1u;
  h *= modifier ? 7673u : 1u;
  h *= mul;
  return static_cast<std::int32_t>(static_cast<std::uint32_t>(h ^ (h >> 32)));
}

bool operator==(const Category& a, const Category& b) { return (a <=> b) == std::strong_ordering::equal; }

std::strong_ordering operator<=>(const Category& a, const Category& b) {
  if (&a == &b) {
    return std::strong_ordering::equal;
  }
  if (const auto c = a.direction_ <=> b.direction_; c != 0) {
    return c;
  }
  if (a.direction_ != Direction::None) {
    if (const auto c = *a.res_ <=> *b.res_; c != 0) {
      return c;
    }
    if (const auto c = *a.arg_ <=> *b.arg_; c != 0) {
      return c;
    }
    if (const auto c = a.modifier <=> b.modifier; c != 0) {
      return c;
    }
  } else if (const auto c = a.atom_ <=> b.atom_; c != 0) {
    return c;
  }
  if (const auto c = a.has_conj <=> b.has_conj; c != 0) {
    return c;
  }
  return a.feature <=> b.feature;
}

bool Category::equals_without_conj(const Category& other) const {
  if (other.direction_ != direction_) {
    return false;
  }
  if (direction_ != Direction::None) {
    return *res_ == *other.res_ && *arg_ == *other.arg_ && modifier == other.modifier && feature == other.feature;
  }
  return atom_ == other.atom_ && feature == other.feature;
}

int Category::depth() const {
  if (!arg_ || modifier) {
    return 0;
  }
  return res_->depth() + 1;
}

int Category::number_of_arguments() const { return arg_ ? res_->number_of_arguments() + 1 : 0; }

int Category::number_of_nominal_arguments() const {
  if (!arg_) {
    return 0;
  }
  return res_->number_of_nominal_arguments() + (is_n(arg_.get()) ? 1 : 0);
}

const Category& Category::argument(int n) const {
  if (n == number_of_arguments()) {
    return argument();
  }
  return result().argument(n);
}

bool Category::argument_is_modifier(int n) const {
  if (n == number_of_arguments()) {
    return modifier;
  }
  return result().argument_is_modifier(n);
}

Category Category::without_features() const {
  if (!arg_) {
    Category copy(atom_);
    copy.has_conj = has_conj;
    copy.composition_arity = composition_arity;
    return copy;
  }
  Category copy = complex(res_->without_features(), arg_->without_features(), direction_);
  copy.has_conj = has_conj;
  copy.composition_arity = composition_arity;
  return copy;
}

namespace {

bool is_atom(const Category* c, Atom a) noexcept {
  return c != nullptr && c->direction() == Direction::None && c->atom() == a;
}

}  // namespace

bool is_n(const Category* c) noexcept { return is_atom(c, atom::N) && !c->has_conj; }
bool is_s(const Category* c) noexcept { return is_atom(c, atom::S) && !c->has_conj; }
bool is_np(const Category* c) noexcept { return is_atom(c, atom::NP); }
bool is_conj(const Category* c) noexcept { return is_atom(c, atom::conj); }

bool is_atomic(const Category* c) noexcept {
  return is_n(c) || is_s(c) || is_np(c) || is_atom(c, atom::PP) || is_conj(c) || is_atom(c, atom::QP) ||
         is_atom(c, atom::M) || is_atom(c, atom::LCP) || is_atom(c, atom::LRB);
}

bool soft_equality(const Category* first, const Category* second) {
  if (first == nullptr || second == nullptr) {
    return first == nullptr && second == nullptr;
  }
  return first->without_features() == second->without_features() || (is_np(first) && is_n(second)) ||
         (is_n(first) && is_np(second));
}

bool soft_np_equality(const Category* first, const Category* second) {
  if (first == nullptr || second == nullptr) {
    return false;
  }
  const Category a = first->without_features();
  const Category b = second->without_features();
  return (is_np(a) || is_n(a)) && (is_n(b) || is_np(b));
}

bool soft_equality_no_conj(const Category& first, const Category& second) {
  Category a = first;
  a.has_conj = false;
  Category b = second;
  b.has_conj = false;
  return soft_equality(&a, &b);
}

// --------------------------------------------------------------- reading

namespace {

// Arrays.copyOfRange with its failure modes.
std::string_view range(std::string_view text, std::size_t from, std::size_t to) {
  if (from > to || from > text.size()) {
    throw CategoryError("malformed category: " + std::string(text));
  }
  return text.substr(from, to - from);
}

char at(std::string_view text, std::size_t index) {
  if (index >= text.size()) {
    throw CategoryError("malformed category: " + std::string(text));
  }
  return text[index];
}

bool ccgbank_modifier(const Category& category) {
  // NP/N is a modifier
  if (soft_np_equality(category.res(), category.arg())) {
    return true;
  }
  if (category.arg() == nullptr || category.arg()->arg() == nullptr || !(*category.arg() == category.result())) {
    return false;
  }
  return is_s(category.arg()->res()) && is_np(category.arg()->arg());
}

// X|X is a modifier when X is atomic or itself a modifier, unless features are involved.
bool reads_as_modifier(const Category& category) {
  if (ccgbank_modifier(category)) {
    return true;
  }
  const Category& res = category.result();
  const Category& arg = category.argument();
  if (!(res == arg)) {
    return false;
  }
  if (res.feature.valid() || arg.feature.valid()) {
    return false;
  }
  return is_atomic(res) || reads_as_modifier(res);
}

// A trailing [feature]: kept (and cut off the text) when it is [conj] or
// follows an atom; a feature inside a complex category is read with its atom.
void trailing_feature(std::string_view& text, Atom& feature, Atoms& atoms) {
  if (at(text, text.size() - 1) != ']' || text.size() <= 1) {
    return;
  }
  std::size_t start = text.size() - 1;
  while (start > 0 && text[start] != '[') {
    --start;
  }
  feature = atoms.intern(range(text, start + 1, text.size() - 1));
  if (feature == atom::conj || atoms.find(text.substr(0, start))) {
    text = text.substr(0, start);
  } else {
    feature = Atom();
  }
}

std::optional<Category> parse(std::string_view text, Atoms& atoms) {
  Atom feature;
  bool conjunction = false;
  trailing_feature(text, feature, atoms);
  if (feature == atom::conj) {
    conjunction = true;
    feature = Atom();
  }
  // Up to two features; the outer one is [conj].
  trailing_feature(text, feature, atoms);

  if (const auto atomic = atoms.find(text)) {
    Category result(*atomic);
    result.feature = feature;
    result.has_conj = conjunction;
    return result;
  }

  int left_open = 0;
  int left_close = 0;
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (text[i] == '(') {
      ++left_open;
    }
    if (text[i] == ')') {
      ++left_close;
    }
    if ((text[i] != '/' && text[i] != '\\') || left_open != left_close) {
      continue;
    }
    bool right_open = false;
    for (std::size_t j = i + 1; j < text.size(); ++j) {
      right_open = right_open || text[j] == '(';
    }
    const std::optional<Category> left =
        left_open > 0 ? parse(range(text, 1, i - 1), atoms) : parse(range(text, 0, i), atoms);
    const bool dot = at(text, i + 1) == '.';
    const std::size_t skip = dot ? 2 : 1;
    const std::optional<Category> right = right_open ? parse(range(text, i + skip + 1, text.size() - 1), atoms)
                                                     : parse(range(text, i + skip, text.size()), atoms);
    if (!left || !right) {
      return std::nullopt;
    }
    Category result = text[i] == '/' ? left->forward(*right) : left->backward(*right);
    if (dot || reads_as_modifier(result)) {
      result.modifier = true;
    }
    if (feature.valid()) {
      result.feature = feature;
    }
    result.has_conj = conjunction;
    return result;
  }
  return std::nullopt;
}

void replace_all(std::string& text, std::string_view from, std::string_view to) {
  for (std::size_t at_ = text.find(from); at_ != std::string::npos; at_ = text.find(from, at_ + to.size())) {
    text.replace(at_, from.size(), to);
  }
}

// Removes every match of the regular expression \[.+?\].
void remove_features(std::string& text) {
  std::string out;
  std::size_t i = 0;
  while (i < text.size()) {
    if (text[i] == '[') {
      const std::size_t close = text.find(']', i + 2);
      // '.' does not match a line break.
      if (close != std::string::npos && text.find('\n', i + 1) > close && text.find('\r', i + 1) > close) {
        i = close + 1;
        continue;
      }
    }
    out += text[i++];
  }
  text = std::move(out);
}

}  // namespace

std::optional<Category> parse_category(std::string_view text, Atoms& atoms) {
  // Co-indexation marks of the Chinese CCGbank are dropped.
  std::string cleaned(text);
  replace_all(cleaned, "~SB", "");
  return parse(cleaned, atoms);
}

std::optional<Category> generalized_composition(const Category& left, const Category& right, bool forward, int depth,
                                                int max_arity, bool soft) {
  if (right.res() == nullptr || left.res() == nullptr) {
    return std::nullopt;
  }
  const Category& left_res = *left.res();
  const Category& left_arg = *left.arg();
  const Category& right_res = *right.res();
  const Category& right_arg = *right.arg();
  if (left_res == left_arg && left_res == right_arg && left_res == right_res &&
      left.direction() == Direction::FW && right.direction() == Direction::BW) {
    return std::nullopt;
  }
  const auto equal = [soft](const Category& a, const Category& b) { return soft ? soft_equality(&a, &b) : a == b; };

  std::optional<Category> result;
  if (forward) {
    if (equal(left_arg, right_res)) {
      result = Category::complex(left_res, right_arg, right.direction());
      result->modifier = left.modifier && right.modifier;
      result->composition_arity = 1;
    } else if (depth < max_arity) {
      if (const auto inner = generalized_composition(left, right_res, forward, depth + 1, max_arity, soft)) {
        result = Category::complex(*inner, right_arg, right.direction());
        result->composition_arity = inner->composition_arity + 1;
      }
    } else {
      return std::nullopt;
    }
  } else {
    if (equal(right_arg, left_res)) {
      result = Category::complex(right_res, left_arg, left.direction());
      result->modifier = left.modifier && right.modifier;
      result->composition_arity = 1;
    } else if (depth < max_arity) {
      if (const auto inner = generalized_composition(left_res, right, forward, depth + 1, max_arity, soft)) {
        result = Category::complex(*inner, left_arg, left.direction());
        result->composition_arity = inner->composition_arity + 1;
      }
    } else {
      return std::nullopt;
    }
  }
  if (!result || result->composition_arity > max_arity) {
    return std::nullopt;
  }
  return result;
}

std::string simplify_ccg(std::string_view category) {
  std::string out(category);
  replace_all(out, "NP", "N");
  replace_all(out, "S[dcl]\\N", "D\\N");  // a declarative keeps its subject
  remove_features(out);
  replace_all(out, "(S\\N)", "S");
  replace_all(out, "D", "S");
  return out;
}

std::string drop_arg_no_feats(std::string_view category) {
  std::string out(category);
  // Chinese CCGbank atoms
  replace_all(out, "M", "N[num]");
  replace_all(out, "QP", "NP");
  replace_all(out, "LCP", "PP[lcp]");
  replace_all(out, "NP", "N");
  replace_all(out, "(S\\N)", "S");
  remove_features(out);
  return out;
}

std::string no_feats(std::string_view category) {
  std::string out(category);
  remove_features(out);
  replace_all(out, "NP", "N");
  return out;
}

std::string clean_semantics_from_category(std::string_view category) {
  // {X}, {Y*}, ... variable annotations
  std::string out;
  for (std::size_t i = 0; i < category.size();) {
    if (category[i] == '{' && i + 2 < category.size() &&
        std::string_view("XYZTUVW_").find(category[i + 1]) != std::string_view::npos) {
      const std::size_t close = category[i + 2] == '*' ? i + 3 : i + 2;
      if (close < category.size() && category[close] == '}') {
        i = close + 1;
        continue;
      }
    }
    out += category[i++];
  }
  replace_all(out, "NP", "N");
  // <1> ... <9> argument numbers
  std::string numbered;
  for (std::size_t i = 0; i < out.size();) {
    if (out[i] == '<' && i + 2 < out.size() && out[i + 1] >= '1' && out[i + 1] <= '9' && out[i + 2] == '>') {
      i += 3;
      continue;
    }
    numbered += out[i++];
  }
  out = std::move(numbered);
  replace_all(out, "[X]", "");
  if (out.empty()) {
    throw CategoryError("empty category");
  }
  if (out.front() == '(' && out.back() == ')') {
    out = out.substr(1, out.size() - 2);
  }
  return out;
}

}  // namespace ccgi::ccg
