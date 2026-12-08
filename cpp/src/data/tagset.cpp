#include "ccgi/data/tagset.hpp"

#include <algorithm>
#include <mutex>

#include "ccgi/io/text_file.hpp"
#include "ccgi/util/java_text.hpp"

namespace ccgi::data {

namespace {
// Not a valid tag name in any corpus format, so it cannot collide with one.
constexpr std::string_view kNullName{"\0null", 5};
}  // namespace

Tagset::Tagset() {
  strings_.emplace_back("NONE");
  for (const char* mark : {":", ".", "?", "!", "»", "«", "“", "”", "(", ")", "{", "}", "[", "]",
                           "<", ">", "-", "--", "``", "''", "\""}) {
    punct_.push_back(intern_locked(mark));
  }
}

Pos Tagset::intern_locked(std::string_view name) {
  const auto it = std::find(strings_.begin(), strings_.end(), name);
  if (it != strings_.end()) {
    return Pos(static_cast<int>(it - strings_.begin()));
  }
  strings_.emplace_back(name);
  return Pos(static_cast<int>(strings_.size() - 1));
}

Pos Tagset::intern(std::string_view name) {
  {
    const std::shared_lock lock(mutex_);
    const auto it = std::find(strings_.begin(), strings_.end(), name);
    if (it != strings_.end()) {
      return Pos(static_cast<int>(it - strings_.begin()));
    }
  }
  const std::unique_lock lock(mutex_);
  return intern_locked(name);
}

std::optional<Pos> Tagset::find(std::string_view name) const {
  const std::shared_lock lock(mutex_);
  const auto it = std::find(strings_.begin(), strings_.end(), name);
  if (it == strings_.end()) {
    return std::nullopt;
  }
  return Pos(static_cast<int>(it - strings_.begin()));
}

Pos Tagset::null_tag() {
  const std::unique_lock lock(mutex_);
  if (null_id_ < 0) {
    null_id_ = intern_locked(kNullName).id();
  }
  return Pos(null_id_);
}

bool Tagset::is_null(Pos tag) const {
  const std::shared_lock lock(mutex_);
  return tag.id() == null_id_;
}

std::string Tagset::name(Pos tag) const {
  const std::shared_lock lock(mutex_);
  if (tag.id() == null_id_) {
    return "null";
  }
  return strings_.at(static_cast<std::size_t>(tag.id()));
}

bool Tagset::is_number(Pos tag) const {
  const std::string text = name(tag);
  return text == "NUM" || text == "CD";
}

void Tagset::read_tag_mapping(const std::filesystem::path& file) {
  const std::vector<std::string> lines = io::read_lines(file);
  read_tag_mapping(lines);
}

void Tagset::read_tag_mapping(std::span<const std::string> lines) {
  const std::unique_lock lock(mutex_);
  for (const std::string& raw : lines) {
    const std::vector<std::string> parts = util::java_split(raw, "//");
    if (parts.empty() || parts[0].empty()) {
      continue;
    }
    const std::vector<std::string> values = util::java_split_whitespace(parts[0]);
    if (values.empty()) {
      continue;
    }
    if (values.size() == 3 && values[2] == "bracket") {
      const Pos left = intern_locked(values[0]);
      const Pos right = intern_locked(values[1]);
      add(punct_, left);
      add(punct_, right);
      add(tags_, left);
      add(tags_, right);
      continue;
    }
    const Pos tag = intern_locked(values[0]);
    add(tags_, tag);
    for (std::size_t i = 1; i < values.size(); ++i) {
      const std::string& kind = values[i];
      if (kind == "verb") add(verbs_, tag);
      if (kind == "top") add(verbs_top_, tag);
      if (kind == "noun") add(nouns_, tag);
      if (kind == "QP") add(qps_, tag);
      if (kind == "M") add(ms_, tag);
      if (kind == "conj") add(conj_, tag);
      if (kind == "punct") add(punct_, tag);
      if (kind == "prep") add(prep_, tag);
    }
  }
  if (verbs_top_.empty()) {
    verbs_top_ = verbs_;
  }
}

std::string Tagset::simple_array(const Set& set) const {
  std::string out;
  for (const Pos tag : set) {
    out += tag.id() == null_id_ ? std::string("null") : strings_[static_cast<std::size_t>(tag.id())];
    out.push_back(' ');
  }
  return out;
}

std::string Tagset::serialize() const {
  const std::shared_lock lock(mutex_);
  return "verbs:\t" + simple_array(verbs_) + "\n" + "nouns:\t" + simple_array(nouns_) + "\n" + "QPs:\t" +
         simple_array(qps_) + "\n" + "Ms:\t" + simple_array(ms_) + "\n" + "TOP:\t" + simple_array(verbs_top_) + "\n" +
         "conj:\t" + simple_array(conj_) + "\n" + "punct:\t" + simple_array(punct_) + "\n" + "prep:\t" +
         simple_array(prep_) + "\n" + "tags:\t" + simple_array(tags_) + "\n";
}

void Tagset::deserialize(std::string_view text) {
  const std::unique_lock lock(mutex_);
  for (const std::string& line : util::java_split(text, "\n")) {
    const std::vector<std::string> fields = util::java_split_whitespace(line);
    if (fields.empty()) {
      continue;
    }
    Set* set = nullptr;
    if (fields[0] == "verbs:") set = &verbs_;
    else if (fields[0] == "QPs:") set = &qps_;
    else if (fields[0] == "Ms:") set = &ms_;
    else if (fields[0] == "nouns:") set = &nouns_;
    else if (fields[0] == "TOP:") set = &verbs_top_;
    else if (fields[0] == "conj:") set = &conj_;
    else if (fields[0] == "punct:") set = &punct_;
    else if (fields[0] == "prep:") set = &prep_;
    else if (fields[0] == "tags:") set = &tags_;
    if (set == nullptr) {
      continue;
    }
    for (std::size_t i = 1; i < fields.size(); ++i) {
      add(*set, intern_locked(fields[i]));
    }
  }
}

void Tagset::add(Set& set, Pos tag) {
  if (!contains(set, tag)) {
    set.push_back(tag);
  }
}

bool Tagset::contains(const Set& set, Pos tag) { return std::find(set.begin(), set.end(), tag) != set.end(); }

#define CCGI_TAGSET_GETTER(method, member)     \
  std::vector<Pos> Tagset::method() const {    \
    const std::shared_lock lock(mutex_);       \
    return member;                             \
  }
CCGI_TAGSET_GETTER(tags, tags_)
CCGI_TAGSET_GETTER(verbs, verbs_)
CCGI_TAGSET_GETTER(verbs_top, verbs_top_)
CCGI_TAGSET_GETTER(nouns, nouns_)
CCGI_TAGSET_GETTER(quantifier_phrases, qps_)
CCGI_TAGSET_GETTER(measures, ms_)
CCGI_TAGSET_GETTER(conjunctions, conj_)
CCGI_TAGSET_GETTER(punctuation, punct_)
CCGI_TAGSET_GETTER(prepositions, prep_)
#undef CCGI_TAGSET_GETTER

#define CCGI_TAGSET_TEST(method, member)       \
  bool Tagset::method(Pos tag) const {         \
    const std::shared_lock lock(mutex_);       \
    return contains(member, tag);              \
  }
CCGI_TAGSET_TEST(is_verb, verbs_)
CCGI_TAGSET_TEST(is_verb_top, verbs_top_)
CCGI_TAGSET_TEST(is_noun, nouns_)
CCGI_TAGSET_TEST(is_conjunction, conj_)
CCGI_TAGSET_TEST(is_punctuation, punct_)
#undef CCGI_TAGSET_TEST

void Tagset::add_tag(Pos tag) {
  const std::unique_lock lock(mutex_);
  add(tags_, tag);
}

void Tagset::add_punctuation_tag(Pos tag) {
  const std::unique_lock lock(mutex_);
  add(punct_, tag);
  add(tags_, tag);
}

void Tagset::remove(Pos tag) {
  const std::unique_lock lock(mutex_);
  for (Set* set : {&tags_, &verbs_, &verbs_top_, &nouns_, &conj_, &punct_, &prep_}) {
    std::erase(*set, tag);
  }
}

std::string Tagset::convert_number(std::string_view word) {
  if (word.size() == 4 && (word.starts_with("19") || word.starts_with("20"))) {
    return "X-YEAR-X";
  }
  if (word.find('/') != std::string_view::npos) {
    return "X-FRAC-X";
  }
  if (word.find(':') != std::string_view::npos) {
    return "X-TIME-X";
  }
  std::string out(word);
  std::replace_if(out.begin(), out.end(), [](char c) { return c >= '0' && c <= '9'; }, 'X');
  return out;
}

}  // namespace ccgi::data
