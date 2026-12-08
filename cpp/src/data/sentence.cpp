#include "ccgi/data/sentence.hpp"

#include <format>
#include <stdexcept>

#include "ccgi/util/java_text.hpp"

namespace ccgi::data {

namespace {

// Language specific shortening of fine tags for the Custom tag scheme.
std::string process_fine_tag(const std::string& tag, const config::Configuration& configuration, const Tagset& tagset) {
  if (configuration.tag_type == config::TagType::Custom && configuration.tagset) {
    if (configuration.tagset->find("dutch") != std::string::npos) {
      return util::java_split(tag, "_").at(0);
    }
    if (configuration.tagset->find("danish") != std::string::npos) {
      const std::string three = tag.substr(0, 3);
      return tagset.find(three) ? three : tag.substr(0, 2);
    }
  }
  return tag;
}

}  // namespace

std::string LexicalToken::print(const WordTable& words, const Tagset& tagset) const {
  return std::format("{:<25} {:<20} {:<10} {:<10} {:<10} {:<10}\n", words.word(word_), words.word(lemma_),
                     tagset.name(tags_[0]), tagset.name(tags_[1]), tagset.name(tags_[2]), tagset.name(tags_[3]));
}

void Sentence::append(LexicalToken token, const Tagset& tagset) {
  if (!tagset.is_punctuation(token.tag(tag_type_))) {
    no_punct_.push_back(tokens_.size());
  }
  tokens_.push_back(std::move(token));
}

void Sentence::add_word(std::string_view conll_line, const ReadContext& context) {
  const config::Configuration& configuration = context.configuration;
  Tagset& tagset = context.tagset;
  std::vector<std::string> s = util::java_split_whitespace(conll_line);
  if (s.size() < (configuration.has_universal_tags ? 6u : 5u)) {
    throw std::runtime_error("malformed corpus line: " + std::string(conll_line));
  }
  const std::int64_t lemma = context.words.lex(s[2]);
  const std::int64_t raw = context.words.lex(s[1]);
  if (s[3].find("null") != std::string::npos) {
    s[3] = "CD";
  }
  const Pos tag = tagset.intern(s[3]);
  s[1] = util::java_to_lower(s[1]);
  question_ = s[1] == "?";
  statement_ = !question_;

  std::string normalised;
  if (tagset.is_number(tag) || (configuration.has_universal_tags && s[5] == "NUM")) {
    normalised = Tagset::convert_number(s[1]);
  } else if (s[1] == "_") {
    normalised = "UNDERSCORE";
  } else {
    normalised = s[1];
  }
  const std::int64_t word = context.words.lex(normalised);

  Pos coarse = tagset.intern(s[3]);
  Pos fine = tagset.intern(process_fine_tag(s[4], configuration, tagset));
  Pos universal = tagset.intern("_");
  if (configuration.has_universal_tags) {
    universal = tagset.intern(s[5]);
  }
  if (s[3] == "_") {
    coarse = universal;
  }
  if (s[4] == "_") {
    fine = universal;
  }
  const std::string fbid = s.size() >= 7 ? s[6] : std::string();

  LexicalToken token(raw, word, lemma, coarse, fine, universal, tagset.intern("_"), fbid);
  if (!configuration.ignore_punctuation && configuration.source != config::Training::supervised &&
      tagset.is_punctuation(token.tag(tag_type_))) {
    // Every punctuation mark is its own tag, named after the (lower-cased) mark.
    const Pos mark = tagset.intern(s[1]);
    token.set_tag(tag_type_, mark);
    tagset.add_punctuation_tag(mark);
    if (configuration.source == config::Training::induction && context.grammar != nullptr) {
      context.grammar->punctuation_tag(s[1]);
    }
  }
  append(std::move(token), tagset);
}

void Sentence::add_word(JsonWord& json_word, std::string_view fbid, const ReadContext& context) {
  const config::Configuration& configuration = context.configuration;
  Tagset& tagset = context.tagset;
  if (!json_word.word) {
    throw std::runtime_error("JSON word without a word form");
  }
  const std::string& form = *json_word.word;
  std::int64_t word = context.words.lex(util::java_to_lower(form));
  question_ = form == "?";
  statement_ = !question_;
  const std::int64_t raw = context.words.lex(form);
  const Pos fine = json_word.pos ? tagset.intern(*json_word.pos) : tagset.null_tag();
  if (!json_word.cpos) {
    json_word.cpos = "_";
  }
  if (!json_word.upos) {
    json_word.upos = "_";
  }
  const Pos coarse = tagset.intern(*json_word.cpos);
  const Pos universal = tagset.intern(*json_word.upos);
  const std::int64_t lemma = context.words.lex(json_word.lemma ? *json_word.lemma : std::string("_"));
  const Pos induced = json_word.cluster ? tagset.intern(*json_word.cluster) : tagset.null_tag();
  if (json_word.pos == "CD" || json_word.upos == "NUM") {
    word = context.words.lex(Tagset::convert_number(form));
  }

  LexicalToken token(raw, word, lemma, coarse, fine, universal, induced, fbid);
  if (json_word.supertags && !json_word.supertags->empty()) {
    if (context.grammar == nullptr) {
      throw std::runtime_error("the corpus assigns categories but no grammar is available to resolve them");
    }
    std::vector<std::int64_t> categories;
    for (const std::optional<std::string>& category : *json_word.supertags) {
      if (!category) {
        throw std::runtime_error("JSON word with a null supertag");
      }
      categories.push_back(context.grammar->supertag(*category, tagset.find(*category).has_value()));
    }
    token.set_categories(std::move(categories));
  }
  if (!configuration.ignore_punctuation && tagset.is_punctuation(token.tag(tag_type_)) &&
      configuration.source != config::Training::supervised) {
    const Pos mark = tagset.intern(form);
    token.set_tag(tag_type_, mark);
    tagset.add_punctuation_tag(mark);
    if (context.grammar != nullptr) {
      context.grammar->punctuation_tag(form);
    }
  }
  append(std::move(token), tagset);
}

void Sentence::compute_first_and_last(const Tagset& tagset) {
  if (ignore_punctuation_) {
    last_word = static_cast<int>(no_punct_.size()) - 1;
    first_word = 0;
    return;
  }
  for (std::size_t i = 0; i < tokens_.size(); ++i) {
    if (!tagset.is_punctuation(tokens_[i].tag(tag_type_))) {
      last_word = static_cast<int>(i);
      if (first_word == -1) {
        first_word = static_cast<int>(i);
      }
    }
  }
}

void Sentence::refactor_punctuation(const Tagset& tagset) {
  no_punct_.clear();
  for (std::size_t i = 0; i < tokens_.size(); ++i) {
    if (!tagset.is_punctuation(tokens_[i].tag(tag_type_))) {
      no_punct_.push_back(i);
    }
  }
}

int Sentence::length() const noexcept {
  return static_cast<int>(ignore_punctuation_ ? no_punct_.size() : tokens_.size());
}

const LexicalToken& Sentence::get(int index) const {
  return ignore_punctuation_ ? get_no_punct(index) : tokens_.at(static_cast<std::size_t>(index));
}

LexicalToken& Sentence::get(int index) {
  return ignore_punctuation_ ? tokens_.at(no_punct_.at(static_cast<std::size_t>(index)))
                             : tokens_.at(static_cast<std::size_t>(index));
}

const LexicalToken& Sentence::get_no_punct(int index) const {
  return tokens_.at(no_punct_.at(static_cast<std::size_t>(index)));
}

std::vector<Pos> Sentence::tags() const {
  std::vector<Pos> result;
  for (int i = 0; i < length(); ++i) {
    result.push_back(tag(i));
  }
  return result;
}

std::vector<Pos> Sentence::tags_with_punct() const {
  std::vector<Pos> result;
  for (const LexicalToken& token : tokens_) {
    result.push_back(token.tag(tag_type_));
  }
  return result;
}

std::string Sentence::as_tags(const Tagset& tagset) const {
  std::string out;
  for (int i = 0; i < length(); ++i) {
    out += tagset.name(tag(i)) + " ";
  }
  return out;
}

std::string Sentence::with_punctuation(const Tagset& tagset) const {
  std::string out;
  for (const LexicalToken& token : tokens_) {
    out += tagset.name(token.fine()) + " ";
  }
  return out;
}

std::string Sentence::as_words(const WordTable& words, int first, int last) const {
  std::string out;
  for (int i = first; i <= last; ++i) {
    out += words.word(get(i).word()) + " ";
  }
  return out;
}

std::string Sentence::to_string(const WordTable& words, const Tagset& tagset) const {
  return sub_string(0, length() - 1, words, tagset);
}

std::string Sentence::sub_string(int first, int last, const WordTable& words, const Tagset& tagset) const {
  std::string out;
  for (int i = first; i <= last; ++i) {
    out += "< " + words.word(get(i).word()) + " " + tagset.name(tag(i)) + " > ";
  }
  return out;
}

std::string Sentence::print(const WordTable& words, const Tagset& tagset) const {
  std::string out;
  for (int i = 0; i < length(); ++i) {
    out += get(i).print(words, tagset);
  }
  out += "\n";
  return out;
}

void Sentence::create_json(const WordTable& words, const Tagset& tagset,
                           const std::vector<std::optional<std::vector<std::string>>>* categories) {
  if (json) {
    return;
  }
  JsonSentence result;
  result.words.emplace();
  for (int index = 0; index < length(); ++index) {
    const LexicalToken& token = get(index);
    JsonWord word;
    word.word = words.word(token.word());
    word.pos = tagset.name(token.fine());
    word.lemma = words.word(token.lemma());
    word.cpos = tagset.name(token.coarse());
    word.upos = tagset.name(token.universal());
    if (categories != nullptr && categories->at(static_cast<std::size_t>(index))) {
      word.supertags.emplace();
      for (const std::string& category : *categories->at(static_cast<std::size_t>(index))) {
        word.supertags->emplace_back(category);
      }
    }
    if (!tagset.is_null(token.induced())) {
      word.cluster = tagset.name(token.induced());
    }
    if (tag_type_ == config::TagType::Induced) {
      word.cluster = tagset.name(token.tag(tag_type_));
    }
    if (!token.fbid().empty()) {
      if (!result.entities) {
        result.entities.emplace();
      }
      result.entities->push_back(JsonEntity{index, 1.0, token.fbid()});
    }
    result.words->push_back(std::move(word));
  }
  json = std::move(result);
}

}  // namespace ccgi::data
