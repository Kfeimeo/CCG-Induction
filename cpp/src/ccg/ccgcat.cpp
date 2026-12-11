#include "ccgi/ccg/ccgcat.hpp"

#include <atomic>
#include <cstddef>
#include <limits>
#include <utility>

namespace ccgi::ccg {

namespace {

using config::CoNLLDependency;

constexpr int FW = CCGcat::FW;
constexpr int BW = CCGcat::BW;

const std::string kNP = "NP";
const std::string kNoun = "N";
const std::string kS = "S";
const std::string kVP = "S\\NP";
constexpr std::string_view kConjFeature = "[conj]";

template <class T>
T& deref(const std::shared_ptr<T>& p) {
  if (!p) {
    throw CCGcatError("null reference");
  }
  return *p;
}

// Only the equality of ids matters, so two process-wide counters do.
int next_of(std::atomic<int>& counter) {
  int current = counter.load();
  int next = 0;
  do {
    next = current < std::numeric_limits<int>::max() ? current + 1 : 0;
  } while (!counter.compare_exchange_weak(current, next));
  return next;
}

int new_id() {
  static std::atomic<int> counter{0};
  return next_of(counter);
}

int new_head_id() {
  static std::atomic<int> counter{1};
  return next_of(counter);
}

// String.indexOf(char, from)
int index_of(const std::string& s, char c, int from = 0) {
  if (from < 0) {
    from = 0;
  }
  if (static_cast<std::size_t>(from) >= s.size()) {
    return -1;
  }
  const std::size_t found = s.find(c, static_cast<std::size_t>(from));
  return found == std::string::npos ? -1 : static_cast<int>(found);
}

// String.substring
std::string substring(const std::string& s, int begin, int end) {
  if (begin < 0 || end < begin || static_cast<std::size_t>(end) > s.size()) {
    throw CCGcatError("cannot read category: " + s);
  }
  return s.substr(static_cast<std::size_t>(begin), static_cast<std::size_t>(end - begin));
}

std::string substring(const std::string& s, int begin) { return substring(s, begin, static_cast<int>(s.size())); }

std::string no_features(const std::string& cat) {
  int open = index_of(cat, '[');
  if (open > -1) {
    std::string out = substring(cat, 0, open);
    int close = index_of(cat, ']', open);
    open = index_of(cat, '[', close);
    while (close > -1 && open > -1) {
      out += substring(cat, close + 1, open);
      close = index_of(cat, ']', open);
      open = index_of(cat, '[', close);
    }
    if (open == -1) {
      out += substring(cat, close + 1);
    }
    return out;
  }
  return cat;
}

bool has_features(const CCGcat& c) { return c.cat_string.find('[') != std::string::npos; }

bool needs_brackets(const std::string& cat) {
  return cat.find('\\') != std::string::npos || cat.find('/') != std::string::npos;
}

std::string slash(const std::string& cat1, char direction, const std::string& cat2) {
  const std::string left = needs_brackets(cat1) ? "(" + cat1 + ")" : cat1;
  const std::string right = needs_brackets(cat2) ? "(" + cat2 + ")" : cat2;
  return left + direction + right;
}

std::string forward(const std::string& cat1, const std::string& cat2) { return slash(cat1, '/', cat2); }
std::string backward(const std::string& cat1, const std::string& cat2) { return slash(cat1, '\\', cat2); }

CatPtr atom(std::string cat) {
  auto node = std::make_shared<CCGcat>();
  node->id = new_id();
  node->head_id = new_head_id();
  node->cat_string = std::move(cat);
  return node;
}

// The function with the given result and argument; its string and direction are set by the caller.
CatPtr function_of(const CatPtr& result, const CatPtr& argument) {
  auto node = std::make_shared<CCGcat>();
  node->id = new_id();
  node->head_id = -1;
  node->argument = argument;
  deref(argument).function = node;
  node->result = result;
  deref(result).function = node;
  node->heads = result->heads;
  return node;
}

// --------------------------------------------------------------- reading

CatPtr parse_cat(std::string cat) {
  if (cat.ends_with(kConjFeature)) {
    cat = cat.substr(0, cat.rfind(kConjFeature));
  }
  const CatPtr node = atom(cat);
  const auto set_result = [&node](const std::string& text) {
    const CatPtr part = parse_cat(text);
    part->function = node;
    node->result = part;
  };
  const auto set_argument = [&node](const std::string& text) {
    const CatPtr part = parse_cat(text);
    part->function = node;
    node->argument = part;
  };
  const int length = static_cast<int>(cat.size());
  if (index_of(cat, '(') == -1 && index_of(cat, ')') == -1) {
    const int fslash = index_of(cat, '/');
    const int bslash = index_of(cat, '\\');
    if (fslash != -1 || bslash != -1) {
      int at = 0;
      if (fslash == -1) {
        at = bslash;
        node->arg_dir = BW;
      }
      if (bslash == -1) {
        at = fslash;
        node->arg_dir = FW;
      }
      set_result(substring(cat, 0, at));
      set_argument(substring(cat, at + 1));
    }
  } else {
    int open = 0;   // unclosed brackets
    int start = 0;  // of the current part
    for (int i = 0; i < length; ++i) {
      const char c = cat[static_cast<std::size_t>(i)];
      if (c == '(') {
        if (open == 0) {
          start = i + 1;
        }
        ++open;
      }
      if ((c == '/' || c == '\\') && open == 0) {
        node->arg_dir = c == '/' ? FW : BW;
        if (!node->result) {
          set_result(substring(cat, start, i));
        }
        start = i + 1;
      }
      if (c == ')') {
        --open;
        if (open == 0) {
          if (!node->result) {
            set_result(substring(cat, start, i));
          } else {
            set_argument(substring(cat, start, i));
          }
        }
      }
      if (i == length - 1 && c != ')') {
        if (!node->result) {
          set_result(substring(cat, start, i + 1));
        } else {
          set_argument(substring(cat, start, i + 1));
        }
      }
    }
  }
  return node;
}

// ------------------------------------------------------------- predicates

bool is_induced_aux_modal(const CCGcat& c) {
  if (c.is_atomic()) {
    return false;
  }
  const std::string& arg = c.argument->cat_string;
  const std::string& res = c.result->cat_string;
  return (arg == "S\\N" || arg == "S/N") && (res == "S\\N" || res == "S/N");
}

bool is_adjunct_cat(const CCGcat& c) {
  bool adjunct = false;
  if (c.argument && c.argument->cat_string == deref(c.result).cat_string) {
    const int index = index_of(c.argument->cat_string, '[');
    if (index > -1) {
      adjunct = c.argument->cat_string.compare(static_cast<std::size_t>(index), 5, "[adj]") == 0;
    } else {
      adjunct = true;
    }
  }
  return adjunct && !is_induced_aux_modal(c);
}

bool is_adjunct_or_determiner_cat(const CCGcat& c) { return c.cat_string == "NP[nb]/N" || is_adjunct_cat(c); }

bool is_induced_modifier(const CCGcat& c) {
  if (c.is_atomic()) {
    return false;
  }
  const std::string& res = c.result->cat_string;
  return res == c.argument->cat_string && res != "S\\N" && res != "S/N";
}

bool is_induced_rel_pron(const CCGcat& c) {
  if (c.is_atomic()) {
    return false;
  }
  const std::string& arg = c.argument->cat_string;
  const std::string& res = c.result->cat_string;
  return ((arg == "S\\N" || arg == "S/N") && (res == "N\\N" || res == "N/N")) ||
         ((arg == "S\\NP" || arg == "S/NP") && (res == "NP\\NP" || res == "NP/NP"));
}

bool matches(const CCGcat& c, const std::string& cat) {
  return c.cat_string == cat || (c.cat_string == kNoun && cat == kNP) || (c.cat_string == kNP && cat == kNoun) ||
         no_features(c.cat_string) == no_features(cat);
}

bool match_recursively(const CCGcat& a, const CatPtr& other) {
  if (!other) {
    return false;
  }
  const CCGcat& b = *other;
  if (a.cat_string == b.cat_string || no_features(a.cat_string) == b.cat_string ||
      no_features(b.cat_string) == a.cat_string) {
    return true;
  }
  if (a.result && a.argument) {
    return match_recursively(*a.argument, b.argument) && match_recursively(*a.result, b.result);
  }
  return false;
}

bool matches(const CCGcat& a, const CatPtr& other) {
  const CCGcat& b = deref(other);
  if (a.cat_string == b.cat_string || (a.cat_string == kNoun && b.cat_string == kNP) ||
      (a.cat_string == kNP && b.cat_string == kNoun)) {
    return true;
  }
  // no features match any features
  if (no_features(a.cat_string) == b.cat_string || no_features(b.cat_string) == a.cat_string) {
    return true;
  }
  // both have features: compare part by part
  if (no_features(b.cat_string) == no_features(a.cat_string)) {
    return match_recursively(a, other);
  }
  return false;
}

// ---------------------------------------------------------------- fields

void set_head_id(CCGcat& c, int head_id) {
  for (CCGcat* node = &c; node != nullptr; node = node->result.get()) {
    node->head_id = head_id;
  }
}

void set_to_extracted(CCGcat& c, bool bounded) {
  c.extracted = true;
  c.bounded = bounded;
}

void mark_dependencies(DepList& deps, bool bounded) {
  if (bounded) {
    deps.set_to_extracted_bounded();
  } else {
    deps.set_to_extracted_unbounded();
  }
}

Deps append_deps(Deps first, const Deps& second) {
  if (second) {
    if (first) {
      first->append(copy(second));
    } else {
      first = copy(second);
    }
  }
  return first;
}

void append_deps(CCGcat& c, const Deps& deps) { c.dependencies = append_deps(c.dependencies, deps); }

void append_heads(CCGcat& c, const HeadWords& head_words) {
  if (head_words) {
    if (c.heads) {
      c.heads->append(head_words);
    } else {
      c.heads = copy(head_words);
    }
  }
}

void set_heads_rec(CCGcat& c, const HeadWords& head_words, int head_id) {
  if (!head_words) {
    return;
  }
  if (c.head_id == head_id) {
    c.heads = copy(head_words);
  }
  if (c.result) {
    set_heads_rec(*c.result, head_words, head_id);
  }
  if (c.argument) {
    set_heads_rec(*c.argument, head_words, head_id);
  }
}

void set_heads_rec(CCGcat& c, const HeadWords& head_words) { set_heads_rec(c, head_words, c.head_id); }

// Every head in `dep_heads` fills the dependencies `deps`; the filled ones are added to
// `filled`. Without heads the dependencies stay open.
Deps apply_ccg_dependencies(CCGcat& c, const Deps& deps, const HeadWords& dep_heads, Deps filled) {
  Deps all;
  if (deps) {
    for (const HeadWordList* head = dep_heads.get(); head != nullptr; head = head->next.get()) {
      const Deps instance = copy(deps);
      for (DepList* dep = instance.get(); dep != nullptr; dep = dep->next.get()) {
        dep->arg_word = head->head_word;
        dep->arg_cat = head->lex_cat;
        dep->arg_index = head->index;
      }
      if (!all) {
        all = instance;
      } else {
        all->append(instance);
      }
    }
    if (all) {
      filled = append_deps(std::move(filled), all);
      all = nullptr;
    } else {
      all = copy(deps);
    }
  }
  c.dependencies = all;
  return filled;
}

void cat_string_reparse(CCGcat& c) {
  if (c.result) {
    cat_string_reparse(*c.result);
    if (c.arg_dir == FW) {
      c.cat_string = forward(c.result->cat_string, deref(c.argument).cat_string);
    } else if (c.arg_dir == BW) {
      c.cat_string = backward(c.result->cat_string, deref(c.argument).cat_string);
    }
  }
}

CCGcat& target(CCGcat& c) {
  CCGcat* node = &c;
  while (node->result) {
    node = node->result.get();
  }
  return *node;
}

// --------------------------------------------------- lexical categories

void adjust_adjs(CCGcat& c) {
  if (c.argument && c.result) {
    adjust_adjs(*c.argument);
    if (is_adjunct_cat(c)) {
      set_head_id(*c.argument, new_head_id());
      c.result = c.argument->copy();
      c.result->dependencies = nullptr;
    }
  }
}

// Walks from the target of a lexical category up to the category itself: every part on
// the way gets the head, every argument a dependency on it.
void assign_heads_deps(CCGcat& start, int i, const HeadWords& head, int head_id) {
  CCGcat* c = &start;
  CatPtr keep;  // the walk follows weak references
  while (c != nullptr) {
    c->head_id = head_id;
    if (!c->heads) {
      c->heads = head;
    }
    if (c->argument) {
      set_head_id(*c->argument, new_head_id());
      if (c->heads) {
        c->argument->dependencies =
            DepList::make("arg", c->heads.get(), nullptr, i, c->arg_dir, is_adjunct_or_determiner_cat(*c));
        ++i;
      }
      // An adjunct passes the category it modifies on.
      if (is_adjunct_cat(*c)) {
        set_head_id(*c->argument, new_head_id());
        c->result = c->argument->copy();
      }
    }
    keep = c->function.lock();
    c = keep.get();
  }
}

void treat_induced_modifier(CCGcat& c) {
  if (is_induced_modifier(c)) {
    if (is_induced_modifier(*c.result)) {
      treat_induced_modifier(*c.result);
    }
    c.argument = c.result->copy();
  }
}

void treat_special_cases(CCGcat& c) {
  if (c.is_atomic()) {
    return;
  }
  treat_induced_modifier(c);
  if (is_induced_aux_modal(c)) {  // (S|N_i)|(S|N_i)
    deref(c.argument).argument = deref(deref(c.result).argument).copy();
  }
  if (is_induced_rel_pron(c)) {  // (N_i|N_i)|(S|N_i)
    c.result->argument = deref(c.result->result).copy();
    c.argument->argument = c.result->result->copy();
    set_to_extracted(*c.argument->argument, true);
  }
}

// ----------------------------------------------------------- unification

// Merges `other` into `c`, part by part: head words are joined, and dependencies that
// meet their head words are filled and collected in `current`.
Deps merge_with(CCGcat& c, const CatPtr& other_ptr, Deps current) {
  CCGcat& other = deref(other_ptr);
  if (!has_features(c) && has_features(other)) {
    c.cat_string = other.cat_string;
  }
  // If result and argument are one category, treat the argument and copy it over.
  if (c.argument && (c.argument->id == deref(c.result).id || deref(other.argument).id == deref(other.result).id)) {
    current = merge_with(*c.argument, other.argument, std::move(current));
    c.result = c.argument->copy();
  } else {
    if (c.argument) {
      current = merge_with(*c.argument, other.argument, std::move(current));
    }
    if (c.result) {
      current = merge_with(*c.result, other.result, std::move(current));
    }
  }
  // If one of them is unbounded, the result is unbounded.
  if (other.extracted && c.dependencies) {
    mark_dependencies(*c.dependencies, other.bounded && c.bounded);
  }
  if (c.extracted && other.dependencies) {
    mark_dependencies(*other.dependencies, other.bounded && c.bounded);
  }
  // The heads; dependencies are filled if they are there.
  if (!c.heads && other.heads) {
    c.heads = copy(other.heads);
    c.head_id = other.head_id;
    if (c.dependencies) {
      current = apply_ccg_dependencies(c, c.dependencies, c.heads, std::move(current));
    }
  } else {
    append_heads(c, other.heads);
    if (c.dependencies && c.heads) {
      current = apply_ccg_dependencies(c, c.dependencies, c.heads, std::move(current));
    }
  }
  // The dependencies
  if (!c.dependencies && other.dependencies) {
    c.dependencies = copy(other.dependencies);
    if (c.heads) {
      current = apply_ccg_dependencies(c, c.dependencies, c.heads, std::move(current));
    }
  } else if (c.dependencies && other.dependencies) {
    if (c.extracted) {
      mark_dependencies(*other.dependencies, c.bounded && other.bounded);
    }
    append_deps(c, other.dependencies);
    if (c.heads) {
      current = apply_ccg_dependencies(c, c.dependencies, c.heads, std::move(current));
    }
  }
  return current;
}

// Assumes that both are the same category.
CatPtr unify(const CatPtr& cat1, const CatPtr& cat2) {
  const bool second = has_features(deref(cat2));
  const CatPtr unified = second ? cat2->copy() : deref(cat1).copy();
  unified->id = new_id();
  Deps unfilled;
  if (unified->filled_dependencies) {
    unfilled = copy_unfilled(unified->filled_dependencies);
  }
  unified->filled_dependencies = merge_with(*unified, second ? cat1 : cat2, std::move(unfilled));
  return unified;
}

// Wherever `c` contains the category with id `cat_id` it becomes `unified`; parts that
// only share its head `head_id` get the new head.
void replace(CCGcat& c, int cat_id, int head_id, const CCGcat& unified) {
  if (c.id == cat_id) {
    c.id = unified.id;
    c.head_id = unified.head_id;
    if (!has_features(c) && has_features(unified)) {
      c.cat_string = unified.cat_string;
    }
    if (unified.heads) {
      c.heads = copy(unified.heads);
    }
    c.dependencies = unified.dependencies ? copy(unified.dependencies) : nullptr;
    if (unified.extracted) {
      set_to_extracted(c, unified.bounded);
    }
  } else {
    if (c.head_id == head_id && c.id != unified.id) {
      if (unified.heads && !c.heads) {
        c.heads = copy(unified.heads);
      }
      c.head_id = unified.head_id;
      if (matches(c, unified.cat_string)) {
        append_deps(c, unified.dependencies);
      }
    }
    if (c.argument) {
      replace(*c.argument, cat_id, head_id, unified);
    }
    if (c.result) {
      replace(*c.result, cat_id, head_id, unified);
    }
  }
}

void replace(CCGcat& c, const CatPtr& old, const CatPtr& unified) {
  if (old && unified) {
    if (old->argument) {
      replace(c, old->argument, unified->argument);
    }
    if (old->result) {
      replace(c, old->result, unified->result);
    }
    replace(c, old->id, old->head_id, *unified);
  }
}

// ---------------------------------------------------------- coordination

// In right node raising (X/Y conj X/Y Y) all forward arguments are long-range dependencies.
void adjust_long_range_deps_rnr(CCGcat& c) {
  if (c.argument && c.arg_dir == FW && c.argument->dependencies) {
    c.argument->dependencies->set_to_extracted_unbounded();
    adjust_long_range_deps_rnr(deref(c.result));
  }
}

void remove_conll_deps(CCGcat& c) {
  c.dependencies = nullptr;
  if (c.argument) {
    remove_conll_deps(*c.argument);
  }
  if (c.result) {
    remove_conll_deps(*c.result);
  }
}

void coordinate_rec(CCGcat& c, const CatPtr& other) {
  if (c.argument) {
    coordinate_rec(*c.argument, deref(other).argument);
  }
  if (c.result) {
    if (c.result->id == deref(c.argument).id) {
      c.result = c.argument->copy();
      c.result->dependencies = nullptr;
    } else {
      coordinate_rec(*c.result, deref(other).result);
    }
  }
  append_heads(c, deref(other).heads);
  append_deps(c, other->dependencies);
}

void add_filled(CCGcat& c, const Deps& dependency) {
  if (!c.filled_dependencies) {
    c.filled_dependencies = copy(dependency);
  } else {
    c.filled_dependencies->append(dependency);
  }
}

// A coordinated adjunct depends on what it modifies through its new head.
void rehead_adjunct(CCGcat& c) {
  if (is_adjunct_cat(c) && c.argument && c.result) {
    const Deps& open = c.argument->dependencies;
    if (open && !open->arg_word) {
      const Deps renewed = DepList::make(open->rel, c.heads.get(), nullptr, open->arg_index, open->arg_dir,
                                         open->modifier);
      c.argument->dependencies = copy(renewed);
      c.result->dependencies = copy(renewed);
    }
  }
}

}  // namespace

// ------------------------------------------------------------------ CCGcat

CatPtr CCGcat::copy() const {
  auto result_copy = std::make_shared<CCGcat>(*this);
  result_copy->heads = heads ? ccg::copy(heads) : nullptr;
  if (dependencies) {
    result_copy->dependencies = ccg::copy(dependencies);
  }
  result_copy->filled_dependencies = filled_dependencies ? ccg::copy(filled_dependencies) : nullptr;
  if (argument) {
    result_copy->argument = argument->copy();
    result_copy->result = deref(result).copy();
    result_copy->result->function = result_copy;
  }
  return result_copy;
}

std::string CCGcat::cat_string_indexed() const {
  struct Printer {
    int head;
    [[nodiscard]] std::string print(const CCGcat& c) const {
      std::string suffix;
      if (c.head_id != head) {
        suffix = "_" + std::to_string(c.head_id);
        if (c.extracted) {
          suffix += c.bounded ? ":B" : ":U";
        }
      }
      if (c.argument) {
        return "(" + print(deref(c.result)) + (c.arg_dir == BW ? "\\" : "/") + print(*c.argument) + ")" + suffix;
      }
      return c.cat_string + suffix;
    }
  };
  if (!argument) {
    return cat_string;
  }
  const Printer printer{head_id};
  // The argument is printed first in Java; printing has no side effects, so the order is free.
  return printer.print(deref(result)) + (arg_dir == BW ? "\\" : "/") + printer.print(*argument);
}

void CCGcat::set_heads(const HeadWords& head_words) { heads = ccg::copy(head_words); }
void CCGcat::set_conj_heads(const HeadWords& head_words) { conj_heads = ccg::copy(head_words); }

CatPtr CCGcat::lex_cat(std::string word, const std::string& cat, int index) {
  const CatPtr lexical = parse_cat(cat);
  adjust_adjs(*lexical);
  lexical->heads = HeadWordList::make(std::move(word), cat, index);
  lexical->head_id = new_head_id();
  assign_heads_deps(target(*lexical), 1, lexical->heads, lexical->head_id);
  treat_special_cases(*lexical);
  return lexical;
}

CatPtr CCGcat::apply(const CatPtr& functor_ptr, const CatPtr& arg) {
  const CCGcat& functor = deref(functor_ptr);
  if (!functor.argument || !matches(*functor.argument, arg)) {
    return nullptr;
  }
  CatPtr applied = deref(functor.result).copy();
  applied->function.reset();
  const CatPtr y = unify(functor.argument, arg);
  replace(*applied, functor.argument, y);
  applied->filled_dependencies = y->filled_dependencies;
  y->filled_dependencies = nullptr;
  if (functor.arg_dir == FW && functor.cat_string == "NP[nb]/N") {
    applied->cat_string = kNP;
  }
  return applied;
}

CatPtr CCGcat::type_raise(const CatPtr& x, const std::string& t_string, int direction) {
  const CCGcat& self = deref(x);
  const CatPtr t = parse_cat(t_string);
  set_head_id(*t, new_head_id());
  const CatPtr new_arg = function_of(t->copy(), x);  // T|X
  new_arg->head_id = t->head_id;
  const CatPtr raised = function_of(t->copy(), new_arg);  // T|(T|X)
  raised->argument->result = raised->result;
  if (direction == FW) {
    new_arg->arg_dir = BW;
    raised->arg_dir = FW;
    new_arg->cat_string = backward(t->cat_string, self.cat_string);
    raised->cat_string = forward(t->cat_string, new_arg->cat_string);
  } else {
    new_arg->arg_dir = FW;
    raised->arg_dir = BW;
    new_arg->cat_string = forward(t->cat_string, self.cat_string);
    raised->cat_string = backward(t->cat_string, new_arg->cat_string);
  }
  raised->function.reset();
  raised->heads = self.heads;
  raised->head_id = self.head_id;
  return raised;
}

CatPtr CCGcat::type_raise_to(const CatPtr& x, const std::string& type_raised) {
  const CCGcat& self = deref(x);
  if (type_raised == "S/(S/NP)") {  // topicalization
    const CatPtr t = parse_cat(kS);
    set_head_id(*t, new_head_id());
    const CatPtr new_arg = function_of(t->copy(), x);
    new_arg->head_id = t->head_id;
    const CatPtr raised = function_of(t->copy(), new_arg);
    raised->argument->result = raised->result;
    new_arg->arg_dir = FW;
    raised->arg_dir = FW;
    new_arg->cat_string = forward(t->cat_string, self.cat_string);
    raised->cat_string = forward(t->cat_string, new_arg->cat_string);
    raised->function.reset();
    raised->heads = self.heads;
    raised->head_id = self.head_id;
    return raised;
  }
  if (type_raised.find('/') != std::string::npos && type_raised.find('\\') != std::string::npos) {
    const CatPtr parsed = parse_cat(type_raised);
    const CCGcat& inner = deref(parsed->argument);
    if (inner.result && inner.result->cat_string == deref(parsed->result).cat_string) {
      return type_raise(x, parsed->result->cat_string, parsed->arg_dir);
    }
  }
  return nullptr;
}

CatPtr CCGcat::compose(const CatPtr& functor_ptr, const CatPtr& arg_ptr) {
  const CCGcat& functor = deref(functor_ptr);
  const CCGcat& arg = deref(arg_ptr);
  if (!functor.argument) {
    return nullptr;
  }
  CatPtr composed = arg.copy();
  composed->function.reset();
  if (functor.heads) {
    // "very + big_red" is "very big", not "very red"
    composed->heads = ccg::copy(is_adjunct_cat(functor) && !is_adjunct_cat(arg) ? arg.heads : functor.heads);
  }
  // Find the part Y|Z.. of the argument whose result is to be replaced by X.
  CatPtr part = composed;
  while (part->result && !matches(*part->result, functor.argument)) {
    part = part->result;
  }
  if (!part->result) {
    return nullptr;
  }
  const CatPtr functor_copy = functor.copy();
  const CatPtr y = unify(functor_copy->argument, part->result);
  replace(*functor_copy, functor_copy->argument, y);
  replace(*composed, part->result, y);
  part->result = deref(functor_copy->result).copy();
  part->result->function = part;
  composed->filled_dependencies = y->filled_dependencies;
  y->filled_dependencies = nullptr;
  cat_string_reparse(*composed);
  // adjust the head
  while (part) {
    if (functor_copy->result->heads) {
      part->heads = ccg::copy(functor_copy->result->heads);
    }
    part->head_id = functor_copy->result->head_id;
    part = part->function.lock();
  }
  return composed;
}

CatPtr CCGcat::coordinate(const CatPtr& cat1_ptr, const CatPtr& cat2_ptr, DepType dep_type,
                          CoNLLDependency style) {
  const CCGcat& cat1 = deref(cat1_ptr);
  const CCGcat& cat2 = deref(cat2_ptr);
  if (!matches(cat1, cat2.cat_string)) {
    return nullptr;
  }
  const CatPtr coordination = cat1.copy();
  coordination->filled_dependencies = nullptr;
  if (dep_type == DepType::CoNLL && style == CoNLLDependency::X2_X1___X2_CC) {
    remove_conll_deps(*coordination);
  }
  adjust_long_range_deps_rnr(*coordination);
  coordinate_rec(*coordination, cat2_ptr);
  if (dep_type != DepType::CoNLL) {
    return coordination;
  }
  switch (style) {
    case CoNLLDependency::CC_X1___CC_X2:  // X1 <- conj -> X2
      add_filled(*coordination, DepList::make("arg", cat2.conj_heads.get(), cat1.heads.get(), 1, BW, false));
      if (cat2.conj_heads) {
        set_heads_rec(*coordination, cat2.conj_heads);  // the conjunction heads everything
        rehead_adjunct(*coordination);
      }
      break;
    case CoNLLDependency::X1_CC___X1_X2: {
      const Deps conj = DepList::make("arg", cat1.heads.get(), cat2.heads.get(), 1, FW, false);
      conj->next = DepList::make("arg", cat1.heads.get(), cat2.conj_heads.get(), 1, FW, false);
      add_filled(*coordination, conj);
      set_heads_rec(*coordination, cat1.heads);
      rehead_adjunct(*coordination);
      break;
    }
    case CoNLLDependency::X1_CC___CC_X2:  // X1 -> conj -> X2
      add_filled(*coordination, DepList::make("arg", cat1.heads.get(), cat2.conj_heads.get(), 1, FW, false));
      set_heads_rec(*coordination, cat1.heads);
      break;
    case CoNLLDependency::X1_X2___X2_CC:  // X2 -> conj, X1 -> X2
      add_filled(*coordination, DepList::make("arg", cat1.heads.get(), cat2.heads.get(), 1, FW, false));
      set_heads_rec(*coordination, cat1.heads);
      break;
    case CoNLLDependency::X2_X1___X2_CC:
      add_filled(*coordination, DepList::make("arg", cat2.heads.get(), cat1.heads.get(), 1, BW, false));
      set_heads_rec(*coordination, cat2.heads);
      break;
    case CoNLLDependency::None:
      break;
  }
  return coordination;
}

CatPtr CCGcat::substitute(const CatPtr& cat1_ptr, const CatPtr& cat2_ptr, DepType dep_type,
                          CoNLLDependency style) {
  const CCGcat& cat1 = deref(cat1_ptr);
  const CCGcat& cat2 = deref(cat2_ptr);
  if (!(cat1.argument && deref(cat1.result).argument && cat1.result->result && cat2.argument && cat2.result &&
        matches(*cat1.argument, cat2.argument) && matches(*cat1.result->argument, cat1.result->result) &&
        matches(*cat1.result->argument, cat2.result))) {
    return nullptr;
  }
  const CatPtr functor = cat1.copy();
  const CatPtr arg = cat2.copy();
  const CatPtr z1 = functor->argument;
  const CatPtr y1 = functor->result->argument;
  const CatPtr z2 = arg->argument;
  const CatPtr y2 = arg->result;
  const CatPtr z3 = coordinate(z1, z2, dep_type, style);
  replace(*functor, z1->id, z1->head_id, deref(z3));
  replace(*arg, z2->id, z2->head_id, *z3);
  const CatPtr y3 = unify(y1, y2);
  replace(*functor, y1, y3);
  replace(*arg, y2, y3);
  CatPtr substituted = functor->result;
  substituted->arg_dir = functor->arg_dir;
  substituted->argument = functor->argument;
  substituted->argument->function = substituted;
  cat_string_reparse(*substituted);
  substituted->filled_dependencies = y3->filled_dependencies;
  y3->filled_dependencies = nullptr;
  if (substituted->result->heads) {
    substituted->heads = ccg::copy(substituted->result->heads);
    substituted->head_id = substituted->result->head_id;
  }
  return substituted;
}

CatPtr CCGcat::punctuation(const CatPtr& cat, const CatPtr& /*punctuation_cat*/) {
  CatPtr kept = deref(cat).copy();
  kept->filled_dependencies = nullptr;
  return kept;
}

CatPtr CCGcat::conjunction(const CatPtr& cat, const CatPtr& conj_cat, DepType dep_type, CoNLLDependency style) {
  const CCGcat& x2 = deref(cat);
  const CatPtr conjunct = x2.copy();
  if (dep_type == DepType::CCG) {
    conjunct->filled_dependencies = nullptr;
    return conjunct;
  }
  const HeadWords& conj_heads = deref(conj_cat).heads;
  switch (style) {
    case CoNLLDependency::CC_X1___CC_X2:
    case CoNLLDependency::X1_CC___CC_X2:  // conj -> X2
      conjunct->filled_dependencies = DepList::make("arg", conj_heads.get(), x2.heads.get(), 2, FW, false);
      conjunct->conj_heads = ccg::copy(conj_heads);
      break;
    case CoNLLDependency::X1_CC___X1_X2:
      conjunct->conj_heads = ccg::copy(conj_heads);
      conjunct->filled_dependencies = nullptr;
      break;
    case CoNLLDependency::X1_X2___X2_CC:
      conjunct->filled_dependencies = DepList::make("arg", x2.heads.get(), conj_heads.get(), 2, BW, false);
      conjunct->conj_heads = ccg::copy(x2.heads);
      break;
    case CoNLLDependency::X2_X1___X2_CC:
      conjunct->filled_dependencies = DepList::make("arg", x2.heads.get(), conj_heads.get(), 2, BW, false);
      conjunct->conj_heads = nullptr;
      break;
    case CoNLLDependency::None:
      break;
  }
  if (style != CoNLLDependency::X2_X1___X2_CC) {
    remove_conll_deps(*conjunct);
  }
  return conjunct;
}

CatPtr CCGcat::type_changing_rule(const CatPtr& daughter_ptr, const std::string& cat) {
  if (!daughter_ptr) {
    return nullptr;
  }
  const CCGcat& daughter = *daughter_ptr;
  const CatPtr changed = parse_cat(cat);
  assign_heads_deps(target(*changed), 1, changed->heads, changed->head_id);
  if (daughter.heads) {
    changed->heads = ccg::copy(daughter.heads);
  }
  changed->filled_dependencies = nullptr;
  // If the arguments of both match, they are the same.
  if (changed->argument && daughter.argument && matches(*changed->argument, daughter.argument->cat_string) &&
      !(daughter.cat_string == "S[to]\\NP" && cat == "NP\\NP") && daughter.cat_string != "S[dcl]\\NP" &&
      daughter.cat_string != "S[b]\\NP") {
    const Deps& open = daughter.argument->dependencies;
    if (open) {
      changed->argument->dependencies = ccg::copy(open);
      if (daughter.arg_dir == FW) {
        changed->argument->dependencies->set_to_extracted_unbounded();
      }
      if (daughter.arg_dir == BW) {
        changed->argument->dependencies->set_to_extracted_bounded();
      }
    }
    // (S\NP)\(S\NP) => S\NP
    if (changed->result && matches(daughter, kVP) && matches(*changed->argument, daughter.cat_string) &&
        matches(*changed->result, daughter.cat_string) && open) {
      Deps& inner_argument = deref(changed->argument->argument).dependencies;
      inner_argument = ccg::copy(open);
      inner_argument->set_to_extracted_bounded();
      Deps& inner_result = deref(changed->result->argument).dependencies;
      inner_result = ccg::copy(open);
      inner_result->set_to_extracted_bounded();
    }
  }
  return changed;
}

}  // namespace ccgi::ccg
