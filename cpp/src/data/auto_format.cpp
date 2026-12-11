#include "ccgi/data/auto_format.hpp"

#include <cstddef>
#include <optional>
#include <utility>

#include "ccgi/util/java_text.hpp"

namespace ccgi::data {

namespace {

void replace_all(std::string& text, std::string_view what, std::string_view with) {
  for (std::size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + with.size())) {
    text.replace(at, what.size(), with);
  }
}

// Field `index` of every leaf; field 0 is the empty text before the category.
std::vector<std::string> leaf_fields(std::string_view derivation, std::size_t index) {
  const std::vector<std::string> pieces = util::java_split(util::java_trim(derivation), "(<L");
  std::vector<std::string> fields;
  for (std::size_t i = 1; i < pieces.size(); ++i) {
    std::string field = util::java_split_whitespace(pieces[i]).at(index);
    replace_all(field, "\\.", "\\");
    replace_all(field, "/.", "/");
    fields.push_back(std::move(field));
  }
  return fields;
}

}  // namespace

std::vector<std::string> auto_to_cats(std::string_view derivation) { return leaf_fields(derivation, 1); }

std::vector<std::string> auto_to_tags(std::string_view derivation, config::AutoType type) {
  return leaf_fields(derivation, type == config::AutoType::CANDC ? 4 : 2);
}

std::vector<std::string> auto_to_words(std::string_view derivation, config::AutoType type) {
  return leaf_fields(derivation, type == config::AutoType::CANDC ? 2 : 4);
}

Sentence sentence_from_auto(std::string_view derivation, const ReadContext& context) {
  const config::Configuration& c = context.configuration;
  const std::vector<std::string> words = auto_to_words(derivation, c.auto_type);
  const std::vector<std::string> tags = auto_to_tags(derivation, c.auto_type);
  const std::vector<std::string> categories = auto_to_cats(derivation);
  Sentence sentence(c);
  for (std::size_t i = 0; i < words.size(); ++i) {
    JsonWord word;
    word.word = words[i];
    word.pos = tags[i];
    if (c.source != config::Training::supervised) {
      word.supertags = std::vector<std::optional<std::string>>{categories[i]};
    }
    sentence.add_word(word, "", context);
  }
  sentence.auto_parse = std::string(derivation);
  return sentence;
}

}  // namespace ccgi::data
