#include "ccgi/data/json_format.hpp"

#include <format>

#include <nlohmann/json.hpp>

#include "ccgi/io/text_file.hpp"
#include "ccgi/util/java_text.hpp"

namespace ccgi::data {

namespace {

using nlohmann::json;

// ---------------------------------------------------------------- reading

std::optional<std::string> opt_string(const json& object, const char* key) {
  const auto it = object.find(key);
  if (it == object.end() || it->is_null()) {
    return std::nullopt;
  }
  if (it->is_string()) {
    return it->get<std::string>();
  }
  return it->dump();  // Gson coerces numbers and booleans to strings
}

int to_int(const json& value) {
  if (value.is_string()) {
    return util::java_parse_int(value.get<std::string>());
  }
  return static_cast<int>(value.get<double>());
}

double to_double(const json& value) {
  if (value.is_string()) {
    return util::java_parse_double(value.get<std::string>());
  }
  return value.get<double>();
}

int int_or(const json& object, const char* key, int fallback) {
  const auto it = object.find(key);
  return it == object.end() || it->is_null() ? fallback : to_int(*it);
}

double double_or(const json& object, const char* key, double fallback) {
  const auto it = object.find(key);
  return it == object.end() || it->is_null() ? fallback : to_double(*it);
}

std::optional<int> opt_int(const json& object, const char* key) {
  const auto it = object.find(key);
  if (it == object.end() || it->is_null()) {
    return std::nullopt;
  }
  return to_int(*it);
}

const json* array_member(const json& object, const char* key) {
  const auto it = object.find(key);
  if (it == object.end() || it->is_null()) {
    return nullptr;
  }
  if (!it->is_array()) {
    throw JsonError(std::string("\"") + key + "\" must be an array");
  }
  return &*it;
}

JsonWord read_word(const json& o) {
  JsonWord word;
  word.ner = opt_string(o, "ner");
  word.word = opt_string(o, "word");
  word.lemma = opt_string(o, "lemma");
  word.cluster = opt_string(o, "cluster");
  word.pos = opt_string(o, "pos");
  word.cpos = opt_string(o, "cpos");
  word.upos = opt_string(o, "upos");
  if (const json* tags = array_member(o, "supertags")) {
    word.supertags.emplace();
    for (const json& tag : *tags) {
      word.supertags->push_back(tag.is_null() ? std::nullopt : std::optional(tag.get<std::string>()));
    }
  }
  return word;
}

JsonParse read_parse(const json& o) {
  JsonParse parse;
  parse.syn_par = opt_string(o, "synPar");
  if (const json* deps = array_member(o, "depParse")) {
    parse.dep_parse.emplace();
    for (const json& d : *deps) {
      if (d.is_null()) {
        parse.dep_parse->emplace_back();
        continue;
      }
      parse.dep_parse->push_back(PargDep{opt_string(d, "category"), int_or(d, "slot", 0), int_or(d, "dependent", 0),
                                         int_or(d, "head", 0), opt_string(d, "bounded")});
    }
  }
  if (const json* deps = array_member(o, "conllParse")) {
    parse.conll_parse.emplace();
    for (const json& d : *deps) {
      if (d.is_null()) {
        parse.conll_parse->emplace_back();
        continue;
      }
      parse.conll_parse->push_back(CoNLLDep{int_or(d, "index", 0), int_or(d, "head", 0), opt_string(d, "label")});
    }
  }
  parse.score = double_or(o, "score", 0.0);
  return parse;
}

std::optional<std::vector<JsonParse>> read_parses(const json& object, const char* key) {
  const json* array = array_member(object, key);
  if (array == nullptr) {
    return std::nullopt;
  }
  std::vector<JsonParse> parses;
  for (const json& p : *array) {
    parses.push_back(read_parse(p));
  }
  return parses;
}

// ---------------------------------------------------------------- writing

// Writes the members of one JSON object, skipping absent values as Gson does.
class ObjectWriter {
 public:
  explicit ObjectWriter(std::string& out) : out_(out) { out_.push_back('{'); }
  ~ObjectWriter() { out_.push_back('}'); }

  void string(std::string_view key, const std::optional<std::string>& value) {
    if (value) {
      name(key);
      util::append_json_string(out_, *value);
    }
  }
  void integer(std::string_view key, int value) {
    name(key);
    out_ += std::to_string(value);
  }
  void integer(std::string_view key, const std::optional<int>& value) {
    if (value) {
      integer(key, *value);
    }
  }
  void number(std::string_view key, double value) {
    name(key);
    out_ += util::java_double_to_string(value);
  }
  /// Starts a member whose value the caller appends.
  void name(std::string_view key) {
    if (!first_) {
      out_.push_back(',');
    }
    first_ = false;
    util::append_json_string(out_, key);
    out_.push_back(':');
  }

 private:
  std::string& out_;
  bool first_ = true;
};

template <typename T, typename F>
void write_array(std::string& out, const std::vector<T>& items, F&& write_item) {
  out.push_back('[');
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (i != 0) {
      out.push_back(',');
    }
    write_item(items[i]);
  }
  out.push_back(']');
}

template <typename T, typename F>
void write_nullable_array(std::string& out, const std::vector<std::optional<T>>& items, F&& write_item) {
  write_array(out, items, [&](const std::optional<T>& item) {
    if (item) {
      write_item(*item);
    } else {
      out += "null";
    }
  });
}

void write_parses(std::string& out, const std::vector<JsonParse>& parses) {
  write_array(out, parses, [&out](const JsonParse& parse) {
    ObjectWriter w(out);
    w.string("synPar", parse.syn_par);
    if (parse.dep_parse) {
      w.name("depParse");
      write_nullable_array(out, *parse.dep_parse, [&out](const PargDep& dep) {
        ObjectWriter d(out);
        d.string("category", dep.category);
        d.integer("slot", dep.slot);
        d.integer("dependent", dep.dependent);
        d.integer("head", dep.head);
        d.string("bounded", dep.bounded);
      });
    }
    if (parse.conll_parse) {
      w.name("conllParse");
      write_nullable_array(out, *parse.conll_parse, [&out](const CoNLLDep& dep) {
        ObjectWriter d(out);
        d.integer("index", dep.index);
        d.integer("head", dep.head);
        d.string("label", dep.label);
      });
    }
    w.number("score", parse.score);
  });
}

}  // namespace

JsonSentence JsonSentence::parse(std::string_view text) {
  json root;
  try {
    root = json::parse(text);
  } catch (const json::exception& e) {
    throw JsonError(e.what());
  }
  if (!root.is_object()) {
    throw JsonError("a JSON sentence must be an object");
  }
  JsonSentence s;
  try {
    if (const json* entities = array_member(root, "entities")) {
      s.entities.emplace();
      for (const json& e : *entities) {
        s.entities->push_back(JsonEntity{int_or(e, "index", 0), double_or(e, "score", 0.0), opt_string(e, "entity")});
      }
    }
    if (const json* words = array_member(root, "words")) {
      s.words.emplace();
      for (const json& w : *words) {
        s.words->push_back(read_word(w));
      }
    }
    s.syn_pars = read_parses(root, "synPars");
    s.gold_syn_pars = read_parses(root, "goldSynPars");
    s.sentence = opt_string(root, "sentence");
    s.parses = double_or(root, "parses", 0.0);
    if (const json* answers = array_member(root, "answerSubset")) {
      s.answer_subset.emplace();
      for (const json& a : *answers) {
        s.answer_subset->push_back(a.get<std::string>());
      }
    }
    s.bounded_var_count = opt_int(root, "boundedVarCount");
    s.free_var_count = opt_int(root, "freeVarCount");
    s.free_entity_count = opt_int(root, "freeEntityCount");
    s.foreign_entity_count = opt_int(root, "foreignEntityCount");
    s.negation_count = opt_int(root, "negationCount");
  } catch (const json::exception& e) {
    throw JsonError(e.what());
  } catch (const std::invalid_argument& e) {
    throw JsonError(e.what());
  }
  return s;
}

std::string JsonSentence::to_string() {
  if (words) {
    for (JsonWord& word : *words) {
      if (word.lemma && (word.upos == "NUM" || word.pos == "CD")) {
        word.word = std::move(word.lemma);
        word.lemma.reset();
      }
    }
  }
  return to_json();
}

std::string JsonSentence::to_json() const {
  std::string out;
  {
    ObjectWriter w(out);
    if (entities) {
      w.name("entities");
      write_array(out, *entities, [&out](const JsonEntity& entity) {
        ObjectWriter e(out);
        e.integer("index", entity.index);
        e.number("score", entity.score);
        e.string("entity", entity.entity);
      });
    }
    if (words) {
      w.name("words");
      write_array(out, *words, [&out](const JsonWord& word) {
        ObjectWriter o(out);
        o.string("ner", word.ner);
        o.string("word", word.word);
        o.string("lemma", word.lemma);
        o.string("cluster", word.cluster);
        o.string("pos", word.pos);
        o.string("cpos", word.cpos);
        o.string("upos", word.upos);
        if (word.supertags) {
          o.name("supertags");
          write_nullable_array(out, *word.supertags,
                               [&out](const std::string& tag) { util::append_json_string(out, tag); });
        }
      });
    }
    if (syn_pars) {
      w.name("synPars");
      write_parses(out, *syn_pars);
    }
    if (gold_syn_pars) {
      w.name("goldSynPars");
      write_parses(out, *gold_syn_pars);
    }
    w.string("sentence", sentence);
    w.number("parses", parses);
    if (answer_subset) {
      w.name("answerSubset");
      write_array(out, *answer_subset, [&out](const std::string& answer) { util::append_json_string(out, answer); });
    }
    w.integer("boundedVarCount", bounded_var_count);
    w.integer("freeVarCount", free_var_count);
    w.integer("freeEntityCount", free_entity_count);
    w.integer("foreignEntityCount", foreign_entity_count);
    w.integer("negationCount", negation_count);
  }
  return out;
}

std::string JsonSentence::fbid_for_entity(int index) const {
  if (entities) {
    for (const JsonEntity& entity : *entities) {
      if (entity.index == index) {
        return entity.entity.value_or("");
      }
    }
  }
  return "";
}

int JsonSentence::length_no_punct() const {
  int count = 0;
  if (words) {
    for (const JsonWord& word : *words) {
      count += word.upos == "." ? 0 : 1;
    }
  }
  return count;
}

std::vector<JsonSentence> JsonSentence::read_json(const std::filesystem::path& file) {
  std::vector<JsonSentence> sentences;
  for (const std::string& line : io::read_lines(file)) {
    sentences.push_back(parse(line));
  }
  return sentences;
}

std::vector<JsonSentence> JsonSentence::read_auto(const std::filesystem::path& file) {
  std::vector<JsonSentence> sentences;
  for (const std::string& line : io::read_lines(file)) {
    if (line.empty()) {
      throw JsonError("an empty line in " + file.string());  // Java: StringIndexOutOfBounds
    }
    if (line.front() != '(') {
      continue;
    }
    const std::vector<std::string> leaves = util::java_split(line, "(<L");
    JsonSentence sentence;
    JsonParse parse;
    parse.syn_par = line;
    sentence.syn_pars = std::vector<JsonParse>{std::move(parse)};
    sentence.words.emplace();
    for (std::size_t i = 1; i < leaves.size(); ++i) {
      const std::vector<std::string> leaf =
          util::java_split_whitespace(util::java_split(leaves[i], ">)").at(0));
      JsonWord word;
      if (leaf.size() == 6) {  // "" category tag tag word annotation
        word.pos = leaf[2];
        word.word = leaf[4];
      } else {  // C&C: "" category word lemma tag ...
        word.word = leaf.at(2);
        word.pos = leaf.at(4);
      }
      sentence.words->push_back(std::move(word));
    }
    sentences.push_back(std::move(sentence));
  }
  return sentences;
}

std::vector<JsonSentence> JsonSentence::read_conll(const std::filesystem::path& file, bool with_upos) {
  std::vector<JsonSentence> sentences;
  // Words are placed by their index column, so a sentence may have gaps until it is complete.
  std::vector<std::optional<JsonWord>> words;
  JsonSentence current;
  bool open = false;  // a sentence has been started (and possibly already stored once)
  const std::size_t shift = with_upos ? 1 : 0;

  const auto store = [&] {
    current.words.emplace();
    for (auto& word : words) {
      if (word) {
        current.words->push_back(*word);
      }
    }
    sentences.push_back(current);
  };

  for (const std::string& line : io::read_lines(file)) {
    const std::string_view trimmed = util::java_trim(line);
    if (trimmed.empty()) {
      if (open) {
        store();
      }
      continue;
    }
    const std::vector<std::string> split = util::java_split_whitespace(trimmed);
    if (split.size() < 5 + shift) {
      throw JsonError("malformed CoNLL line: " + line);
    }
    const int index = util::java_parse_int(split[0]) - 1;
    if (index < 0) {
      throw JsonError("malformed CoNLL line: " + line);
    }
    if (index == 0) {
      current = JsonSentence{};
      words.clear();
      open = true;
    } else if (!open) {
      throw JsonError("CoNLL sentence does not start at index 1: " + line);
    }
    const auto position = static_cast<std::size_t>(index);
    words.resize(position + 1);
    JsonWord word;
    word.word = split[1];
    word.lemma = split[2];
    word.cpos = split[3];
    word.pos = split[4];
    if (with_upos) {
      word.upos = split[5];
    } else if (split[4] == "-1") {
      word.upos = ".";
    } else {
      word.upos = "O";
    }
    words[position] = std::move(word);

    const auto ensure_parse = [&current] {
      if (!current.syn_pars) {
        current.syn_pars.emplace(1);
        current.syn_pars->front().conll_parse.emplace();
      }
    };
    if (split.size() > 6 + shift && split[6 + shift] != "_") {
      ensure_parse();
      current.syn_pars->front().conll_parse->resize(position + 1);
    }
    if (split.size() > 7 + shift && split[7 + shift] != "_") {
      ensure_parse();
      auto& deps = *current.syn_pars->front().conll_parse;
      if (deps.size() <= position) {
        throw JsonError("CoNLL label without a head: " + line);
      }
      deps[position] = CoNLLDep{index + 1, util::java_parse_int(split[6 + shift]), split[7 + shift]};
    }
  }
  // A file that does not end in a blank line still yields its last sentence.
  // (When it does, the reference stores that sentence a second time; so do we.)
  if (open) {
    current.words.emplace();
    for (auto& word : words) {
      if (word) {
        current.words->push_back(*word);
      }
    }
    if (!current.empty()) {
      sentences.push_back(current);
    }
  }
  return sentences;
}

namespace {

// String.format("%-Ns"): padded on the right to N UTF-16 code units.
std::string left(const std::optional<std::string>& value, std::size_t width) {
  std::string text = value.value_or("null");
  std::size_t units = 0;
  for (const char ch : text) {
    const auto byte = static_cast<unsigned char>(ch);
    if ((byte & 0xC0U) != 0x80U) {
      units += byte >= 0xF0U ? 2 : 1;
    }
  }
  if (units < width) {
    text.append(width - units, ' ');
  }
  return text;
}

}  // namespace

std::string JsonSentence::parg_string(const std::vector<PargDep>& deps) const {
  std::string out = "<s> " + std::to_string(deps.size()) + "\n";
  for (const PargDep& dep : deps) {
    out += std::format("{:2d}\t{:2d}\t{}\t{:<2d}\t{}\t{}\t{}\n", dep.dependent, dep.head, left(dep.category, 20),
                       dep.slot, left(words->at(static_cast<std::size_t>(dep.dependent)).word, 10),
                       left(words->at(static_cast<std::size_t>(dep.head)).word, 10),
                       left(dep.bounded.value_or(""), 4));
  }
  return out + "<\\s>";
}

std::string JsonSentence::conll_string(const std::vector<CoNLLDep>& deps) const {
  std::string out;
  for (const CoNLLDep& dep : deps) {
    const JsonWord& word = words->at(static_cast<std::size_t>(dep.index - 1));
    out += std::format("{:3d}\t{}\t{}\t{}\t{}\t{}\t_\t{:<3d}\t{}\n", dep.index, left(word.word, 10),
                       left(word.lemma, 10), left(word.cpos, 5), left(word.pos, 5), left(word.upos, 5), dep.head,
                       dep.label.value_or("null"));
  }
  return out;
}

}  // namespace ccgi::data
