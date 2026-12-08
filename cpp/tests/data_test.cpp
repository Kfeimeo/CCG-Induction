#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "ccgi/config/configuration.hpp"
#include "ccgi/data/sentences.hpp"
#include "ccgi/data/tagset.hpp"
#include "ccgi/data/word_table.hpp"
#include "ccgi/util/hash.hpp"
#include "ccgi/util/java_text.hpp"
#include "golden.hpp"

namespace {

using namespace ccgi;
using config::Configuration;
using data::Pos;
using data::Tagset;

std::filesystem::path write_temp(const std::string& name, const std::string& content) {
  const auto path = std::filesystem::temp_directory_path() / ("ccgi_data_test_" + name);
  std::ofstream(path, std::ios::binary) << content;
  return path;
}

std::string absolute(const std::string& repo_relative) { return (test::repo_root() / repo_relative).string(); }

// Records what a grammar would be asked to do.
struct RecordingSink : data::GrammarSink {
  std::vector<std::string> punctuation;
  std::vector<std::pair<std::string, bool>> supertags;
  void punctuation_tag(std::string_view tag) override { punctuation.emplace_back(tag); }
  std::int64_t supertag(std::string_view category, bool is_tag) override {
    supertags.emplace_back(category, is_tag);
    return util::hash(category);
  }
};

// ------------------------------------------------------------------ Tagset

TEST(Tagset, InternIsStable) {
  Tagset tagset;
  const Pos a = tagset.intern("NN");
  EXPECT_EQ(tagset.intern("NN"), a);
  EXPECT_NE(tagset.intern("VB"), a);
  EXPECT_EQ(tagset.name(a), "NN");
  EXPECT_EQ(tagset.find("NN"), a);
  EXPECT_FALSE(tagset.find("XX"));
  EXPECT_EQ(tagset.name(Tagset::none()), "NONE");
}

TEST(Tagset, NullTag) {
  Tagset tagset;
  const Pos null = tagset.null_tag();
  EXPECT_TRUE(tagset.is_null(null));
  EXPECT_FALSE(tagset.is_null(tagset.intern("null")));
  EXPECT_EQ(tagset.name(null), "null");
  EXPECT_EQ(tagset.null_tag(), null);
}

TEST(Tagset, BuiltInPunctuation) {
  Tagset tagset;
  for (const char* mark : {".", "?", "!", ":", "(", ")", "--", "``", "''", "\"", "“"}) {
    EXPECT_TRUE(tagset.is_punctuation(tagset.intern(mark))) << mark;
  }
  EXPECT_FALSE(tagset.is_punctuation(tagset.intern(",")));
  EXPECT_TRUE(tagset.tags().empty());
}

TEST(Tagset, ReadsMappingLines) {
  Tagset tagset;
  const std::vector<std::string> lines{
      "// header", "", "VB verb top // comment", "VBD   verb", "NN noun", ", punct conj", "`` '' bracket", "CD noun QP",
      "IN prep", "M M"};
  tagset.read_tag_mapping(lines);
  EXPECT_TRUE(tagset.is_verb(tagset.intern("VBD")));
  EXPECT_TRUE(tagset.is_verb_top(tagset.intern("VB")));
  EXPECT_FALSE(tagset.is_verb_top(tagset.intern("VBD")));
  EXPECT_TRUE(tagset.is_noun(tagset.intern("NN")));
  EXPECT_TRUE(tagset.is_conjunction(tagset.intern(",")));
  EXPECT_TRUE(tagset.is_punctuation(tagset.intern(",")));
  EXPECT_EQ(tagset.quantifier_phrases(), std::vector<Pos>{tagset.intern("CD")});
  EXPECT_EQ(tagset.measures(), std::vector<Pos>{tagset.intern("M")});
  EXPECT_EQ(tagset.prepositions(), std::vector<Pos>{tagset.intern("IN")});
  EXPECT_EQ(tagset.tags().size(), 9u);
}

TEST(Tagset, VerbsBecomeTopWhenNoneIsMarked) {
  Tagset tagset;
  const std::vector<std::string> lines{"VB verb", "VBD verb"};
  tagset.read_tag_mapping(lines);
  EXPECT_EQ(tagset.verbs_top(), tagset.verbs());
}

TEST(Tagset, SerializeRoundTrip) {
  Tagset original;
  original.read_tag_mapping(test::repo_root() / "src/main/resources/english.pos.map");
  Tagset copy;
  copy.deserialize(original.serialize());
  EXPECT_EQ(copy.serialize(), original.serialize());
}

TEST(Tagset, RemoveAndAdd) {
  Tagset tagset;
  const std::vector<std::string> lines{"VB verb", "NN noun"};
  tagset.read_tag_mapping(lines);
  const Pos vb = tagset.intern("VB");
  tagset.remove(vb);
  EXPECT_FALSE(tagset.is_verb(vb));
  EXPECT_EQ(tagset.tags(), std::vector<Pos>{tagset.intern("NN")});
  const Pos mark = tagset.intern("~");
  tagset.add_punctuation_tag(mark);
  tagset.add_punctuation_tag(mark);
  EXPECT_TRUE(tagset.is_punctuation(mark));
  EXPECT_EQ(tagset.tags().size(), 2u);
}

TEST(Tagset, ConvertNumber) {
  EXPECT_EQ(Tagset::convert_number("1946"), "X-YEAR-X");
  EXPECT_EQ(Tagset::convert_number("2026"), "X-YEAR-X");
  EXPECT_EQ(Tagset::convert_number("1846"), "XXXX");
  EXPECT_EQ(Tagset::convert_number("3/4"), "X-FRAC-X");
  EXPECT_EQ(Tagset::convert_number("10:30"), "X-TIME-X");
  EXPECT_EQ(Tagset::convert_number("1,234.5"), "X,XXX.X");
  EXPECT_EQ(Tagset::convert_number("two"), "two");
}

// --------------------------------------------------------------- WordTable

TEST(WordTable, IdsAreHashes) {
  data::WordTable words;
  const std::int64_t id = words.lex("steedman");
  EXPECT_EQ(id, util::hash("steedman"));
  EXPECT_EQ(words.lex("steedman"), id);
  EXPECT_EQ(words.word(id), "steedman");
  EXPECT_TRUE(words.contains(id));
  EXPECT_FALSE(words.contains(id + 1));
  EXPECT_EQ(words.size(), 1u);
  EXPECT_THROW(static_cast<void>(words.word(12345)), std::out_of_range);
}

TEST(WordTable, ConcurrentUse) {
  data::WordTable words;
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&words] {
      for (int i = 0; i < 2000; ++i) {
        const std::string word = "w" + std::to_string(i);
        EXPECT_EQ(words.word(words.lex(word)), word);
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  EXPECT_EQ(words.size(), 2000u);
}

// ------------------------------------------------ corpus reading vs. Java

class GoldenCorpus : public testing::TestWithParam<const char*> {};

TEST_P(GoldenCorpus, SentencesAndTagsetMatchJava) {
  const std::string name = GetParam();
  Configuration c = Configuration::from_file(test::repo_root() / "golden" / "configs" / (name + ".properties"));
  Tagset tagset;
  tagset.read_tag_mapping(absolute(*c.tagset));
  data::WordTable words;
  RecordingSink sink;
  std::vector<std::string> files;
  for (const std::string& file : c.train_files) {
    files.push_back(absolute(file));
  }
  data::Sentences corpus({c, tagset, words, &sink}, c.shortest_sentence, c.longest_sentence, files);

  const auto expected = test::read_jsonl(test::golden_dir() / name / "sentences.jsonl.gz");
  ASSERT_FALSE(expected.empty());
  // Two passes: the second one replays the sentences held in memory.
  for (int pass = 0; pass < 2; ++pass) {
    std::size_t count = 0;
    while (data::Sentence* sentence = corpus.next()) {
      ASSERT_LT(count, expected.size());
      const auto& e = expected[count++];
      const std::string where = name + " sentence " + std::to_string(sentence->id);
      EXPECT_EQ(sentence->id, e.at("id").get<int>()) << where;
      EXPECT_EQ(sentence->length(), e.at("length").get<int>()) << where;
      EXPECT_EQ(sentence->length_no_punct(), e.at("lengthNoPunct").get<int>()) << where;
      EXPECT_EQ(sentence->first_word, e.at("firstWord").get<int>()) << where;
      EXPECT_EQ(sentence->last_word, e.at("lastWord").get<int>()) << where;
      EXPECT_EQ(sentence->is_question(), e.at("question").get<bool>()) << where;
      EXPECT_EQ(sentence->is_statement(), e.at("statement").get<bool>()) << where;
      EXPECT_EQ(sentence->as_tags(tagset), e.at("tags").get<std::string>()) << where;
      const auto& tokens = e.at("tokens");
      ASSERT_EQ(static_cast<std::size_t>(sentence->length_with_punct()), tokens.size()) << where;
      for (std::size_t i = 0; i < tokens.size(); ++i) {
        const data::LexicalToken& token = sentence->get_with_punct(static_cast<int>(i));
        const auto& t = tokens[i];
        const std::string at = where + " token " + std::to_string(i);
        EXPECT_EQ(words.word(token.raw_word()), t.at("raw").get<std::string>()) << at;
        EXPECT_EQ(words.word(token.word()), t.at("word").get<std::string>()) << at;
        EXPECT_EQ(std::to_string(token.word()), t.at("wordId").get<std::string>()) << at;
        EXPECT_EQ(words.word(token.lemma()), t.at("lemma").get<std::string>()) << at;
        EXPECT_EQ(tagset.name(token.coarse()), t.at("coarse").get<std::string>()) << at;
        EXPECT_EQ(tagset.name(token.fine()), t.at("fine").get<std::string>()) << at;
        EXPECT_EQ(tagset.name(token.universal()), t.at("universal").get<std::string>()) << at;
        EXPECT_EQ(tagset.name(token.induced()), t.at("induced").get<std::string>()) << at;
        EXPECT_EQ(tagset.name(token.tag(c.tag_type)), t.at("tag").get<std::string>()) << at;
        EXPECT_EQ(tagset.is_punctuation(token.tag(c.tag_type)), t.at("punct").get<bool>()) << at;
        EXPECT_EQ(token.fbid(), t.at("fbid").get<std::string>()) << at;
      }
    }
    EXPECT_EQ(count, expected.size()) << "pass " << pass;
    EXPECT_TRUE(corpus.all_data_has_been_read());
    corpus.reset_index();
  }

  // The tag set after reading: punctuation marks have become tags of their own.
  std::string golden_tagset;
  for (const std::string& line : io::read_lines(test::golden_dir() / name / "tagset.txt")) {
    golden_tagset += line + "\n";
  }
  EXPECT_EQ(tagset.serialize(), golden_tagset);
  // The grammar is told about every punctuation token.
  std::size_t punctuation_tokens = 0;
  for (const auto& e : expected) {
    for (const auto& t : e.at("tokens")) {
      punctuation_tokens += t.at("punct").get<bool>() ? 1 : 0;
    }
  }
  EXPECT_GE(sink.punctuation.size(), punctuation_tokens);
  EXPECT_TRUE(sink.supertags.empty());
}

INSTANTIATE_TEST_SUITE_P(Sets, GoldenCorpus, testing::Values("sample", "tinystories60"));

// ----------------------------------------------------------- reader details

struct Reader {
  Configuration configuration;
  Tagset tagset;
  data::WordTable words;
  RecordingSink sink;
  Reader() {
    const std::vector<std::string> lines{"NN noun", "VB verb", "CD noun", ". punct", ", punct conj"};
    tagset.read_tag_mapping(lines);
  }
  data::ReadContext context() { return {configuration, tagset, words, &sink}; }
};

const char* const kCorpus =
    "1\tDogs\t_\tNN\tNNS\tNOUN\n2\tbark\t_\tVB\tVBP\tVERB\n3\t.\t_\t.\t.\t.\n"
    "\n"
    "1\tIn\t_\tIN\tIN\tADP\n2\t1999\t_\tCD\tCD\tNUM\n3\t,\t_\t,\t,\t.\n4\t3\t_\tCD\tCD\tNUM\n5\tcats\t_\tNN\tNNS\tNOUN\n"
    "6\tslept\t_\tVB\tVBD\tVERB\n7\t?\t_\t.\t.\t.\n";

TEST(Sentences, LengthFilterAndNumbering) {
  Reader r;
  const auto file = write_temp("filter.conll", kCorpus);
  data::Sentences corpus(r.context(), 3, 20, {file.string()});
  data::Sentence* only = corpus.next();
  ASSERT_NE(only, nullptr);
  EXPECT_EQ(only->id, 0);
  EXPECT_EQ(only->length_no_punct(), 5);
  EXPECT_EQ(only->as_words(r.words), "in X-YEAR-X , X cats slept ? ");
  EXPECT_TRUE(only->is_question());
  EXPECT_EQ(only->first_word, 0);
  EXPECT_EQ(only->last_word, 5);
  EXPECT_EQ(corpus.next(), nullptr);
  EXPECT_EQ(corpus.size(), 2u);  // the short sentence is kept in memory, just not handed out
  std::filesystem::remove(file);
}

TEST(Sentences, PunctuationBecomesItsOwnTag) {
  Reader r;
  const auto file = write_temp("punct.conll", kCorpus);
  data::Sentences corpus(r.context(), 1, 20, {file.string()});
  data::Sentence* first = corpus.next();
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(first->as_tags(r.tagset), "NNS VBP . ");
  EXPECT_EQ(first->to_string(r.words, r.tagset), "< dogs NNS > < bark VBP > < . . > ");
  data::Sentence* second = corpus.next();
  ASSERT_NE(second, nullptr);
  EXPECT_EQ(second->as_tags(r.tagset), "IN CD , CD NNS VBD ? ");
  EXPECT_EQ(second->with_punctuation(r.tagset), "IN CD , CD NNS VBD ? ");
  EXPECT_EQ(r.sink.punctuation, (std::vector<std::string>{".", ",", "?"}));
  EXPECT_TRUE(r.tagset.is_punctuation(r.tagset.intern("?")));
  std::filesystem::remove(file);
}

TEST(Sentences, IgnoringPunctuation) {
  Reader r;
  r.configuration.ignore_punctuation = true;
  const auto file = write_temp("ignore.conll", kCorpus);
  data::Sentences corpus(r.context(), 1, 20, {file.string()});
  data::Sentence* first = corpus.next();
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(first->length(), 2);
  EXPECT_EQ(first->length_with_punct(), 3);
  EXPECT_EQ(first->as_tags(r.tagset), "NNS VBP ");
  EXPECT_EQ(first->last_word, 1);
  EXPECT_TRUE(r.sink.punctuation.empty());
  std::filesystem::remove(file);
}

TEST(Sentences, SeveralFilesAndStreaming) {
  Reader r;
  const auto a = write_temp("a.conll", "1\tDogs\t_\tNN\tNNS\tNOUN\n2\tbark\t_\tVB\tVBP\tVERB\n");
  const auto b = write_temp("b.conll.gz", "");
  {
    io::TextWriter writer(b);
    writer.write("1\tCats\t_\tNN\tNNS\tNOUN\n2\tsleep\t_\tVB\tVBP\tVERB\n\n");
    writer.close();
  }
  data::Sentences corpus(r.context(), true, 1, 20, {a.string(), b.string()});
  for (int pass = 0; pass < 2; ++pass) {
    data::Sentence* first = corpus.next();
    ASSERT_NE(first, nullptr);
    EXPECT_EQ(first->as_words(r.words), "dogs bark ");
    data::Sentence* second = corpus.next();
    ASSERT_NE(second, nullptr);
    EXPECT_EQ(second->as_words(r.words), "cats sleep ");
    EXPECT_EQ(second->id, 1);
    EXPECT_EQ(corpus.next(), nullptr);
    corpus.reset_index();
  }
  std::filesystem::remove(a);
  std::filesystem::remove(b);
}

TEST(Sentences, JsonCorpus) {
  Reader r;
  const auto file = write_temp(
      "corpus.json",
      R"({"entities":[{"index":0,"score":1.0,"entity":"m.1"}],"words":[{"word":"Rome","pos":"NNP"},{"word":"has","pos":"VBZ","supertags":["(S\\N)/N"]},{"word":"7","pos":"CD","lemma":"seven"},{"word":"hills","pos":"NNS","cluster":"c3"},{"word":".","pos":"."}]})"
      "\n");
  data::Sentences corpus(r.context(), 1, 20, {file.string()});
  data::Sentence* sentence = corpus.next();
  ASSERT_NE(sentence, nullptr);
  EXPECT_EQ(sentence->as_words(r.words), "rome has X hills . ");
  EXPECT_EQ(sentence->get(0).fbid(), "m.1");
  EXPECT_EQ(r.tagset.name(sentence->get(0).coarse()), "_");
  EXPECT_TRUE(r.tagset.is_null(sentence->get(0).induced()));
  EXPECT_EQ(r.tagset.name(sentence->get(3).induced()), "c3");
  ASSERT_TRUE(sentence->get(1).categories());
  EXPECT_EQ(*sentence->get(1).categories(), std::vector<std::int64_t>{util::hash("(S\\N)/N")});
  EXPECT_EQ(r.sink.supertags, (std::vector<std::pair<std::string, bool>>{{"(S\\N)/N", false}}));
  EXPECT_EQ(r.sink.punctuation, std::vector<std::string>{"."});
  EXPECT_FALSE(sentence->get(0).categories());
  // Missing coarse and universal tags were filled in on the JSON object too.
  EXPECT_EQ(sentence->json->words->at(0).cpos, "_");
  std::filesystem::remove(file);
}

TEST(Sentences, CreateJsonAndWriteToDisk) {
  Reader r;
  const auto file = write_temp("write.conll", "1\tDogs\tdog\tNN\tNNS\tNOUN\tm.9\n2\tbark\t_\tVB\tVBP\tVERB\n");
  const auto out = write_temp("written.json.gz", "");
  data::Sentences corpus(r.context(), 1, 20, {file.string()});
  corpus.load_into_memory();
  corpus.write_to_disk(out.string());
  EXPECT_EQ(io::read_lines(out),
            std::vector<std::string>{
                R"({"entities":[{"index":0,"score":1.0,"entity":"m.9"}],"words":[{"word":"dogs","lemma":"dog","cluster":"_","pos":"NNS","cpos":"NN","upos":"NOUN"},{"word":"bark","lemma":"_","cluster":"_","pos":"VBP","cpos":"VB","upos":"VERB"}],"parses":0.0})"});
  std::filesystem::remove(file);
  std::filesystem::remove(out);
}

TEST(Sentences, RejectsMalformedInput) {
  Reader r;
  const auto shortline = write_temp("short.conll", "1\tDogs\t_\tNN\n");
  data::Sentences bad(r.context(), 1, 20, {shortline.string()});
  EXPECT_THROW(bad.next(), std::runtime_error);
  const auto autofile = write_temp("file.auto", "ID=wsj_0001.1 PARSER=GOLD NUMPARSE=1\n");
  // An AUTO corpus with an id but no derivation holds no sentence.
  data::Sentences empty(r.context(), 1, 20, {autofile.string()});
  EXPECT_EQ(empty.next(), nullptr);
  EXPECT_THROW(data::Sentences(r.context(), 1, 20, {"/no/such/corpus"}), std::runtime_error);
  std::filesystem::remove(shortline);
  std::filesystem::remove(autofile);
}

TEST(LexicalToken, WordOrTagAndPrint) {
  Reader r;
  data::Sentence sentence(r.configuration);
  sentence.add_word("1\tDogs\tdog\tNN\tNNS\tNOUN", r.context());
  const data::LexicalToken& token = sentence.get(0);
  std::set<std::int64_t> learned;
  EXPECT_EQ(r.words.word(token.word_or_tag(learned, r.words, r.tagset, r.configuration.tag_type)), "UNK:NNS");
  learned.insert(token.word());
  EXPECT_EQ(token.word_or_tag(learned, r.words, r.tagset, r.configuration.tag_type), token.word());
  EXPECT_EQ(token.print(r.words, r.tagset),
            "dogs                      dog                  NN         NNS        NOUN       _         \n");
  EXPECT_EQ(sentence.print(r.words, r.tagset), token.print(r.words, r.tagset) + "\n");
}

}  // namespace
