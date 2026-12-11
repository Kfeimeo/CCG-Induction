#include <gtest/gtest.h>

#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "ccgi/ccg/ccgcat.hpp"
#include "golden.hpp"

namespace {

using namespace ccgi;
using ccg::CatPtr;
using ccg::CCGcat;
using ccg::DepType;
using config::CoNLLDependency;
using nlohmann::json;

// Prints a category like the Java exporter (GoldenCCGcat.Dumper): every field of every
// reachable object, objects numbered as they are met and printed once, ids renumbered.
class Dumper {
 public:
  json cat(const CatPtr& c) {
    if (!c) {
      return nullptr;
    }
    json rec = json::object();
    if (seen(c.get(), rec)) {
      return rec;
    }
    rec["id"] = renumber(ids_, c->id);
    rec["head"] = renumber(head_ids_, c->head_id);
    rec["cat"] = c->cat_string;
    rec["dir"] = c->arg_dir;
    rec["extracted"] = c->extracted;
    rec["bounded"] = c->bounded;
    rec["heads"] = heads(c->heads);
    rec["conjHeads"] = heads(c->conj_heads);
    rec["deps"] = deps(c->dependencies);
    rec["filled"] = deps(c->filled_dependencies);
    rec["arg"] = cat(c->argument);
    rec["res"] = cat(c->result);
    return rec;
  }

  // cat_string_indexed with the head ids renumbered like the dump
  std::string indexed(const CCGcat& c) {
    const std::string text = c.cat_string_indexed();
    std::string out;
    for (std::size_t i = 0; i < text.size(); ++i) {
      out += text[i];
      std::size_t end = i + 1;
      if (text[i] == '_' && end < text.size() && text[end] == '-') {
        ++end;
      }
      const std::size_t digits = end;
      while (end < text.size() && text[end] >= '0' && text[end] <= '9') {
        ++end;
      }
      if (text[i] == '_' && end > digits) {
        out += std::to_string(renumber(head_ids_, std::stoi(text.substr(i + 1, end - i - 1))));
        i = end - 1;
      }
    }
    return out;
  }

 private:
  static int renumber(std::map<int, int>& map, int value) {
    return map.try_emplace(value, static_cast<int>(map.size())).first->second;
  }

  bool seen(const void* object, json& rec) {
    const auto [it, fresh] = objects_.try_emplace(object, static_cast<int>(objects_.size()));
    rec["o"] = it->second;
    return !fresh;
  }

  static json text(const std::optional<std::string>& value) { return value ? json(*value) : json(nullptr); }

  json heads(const ccg::HeadWords& list) {
    if (!list) {
      return nullptr;
    }
    json out = json::array();
    for (const ccg::HeadWordList* node = list.get(); node != nullptr; node = node->next.get()) {
      json rec = json::object();
      const bool known = seen(node, rec);
      if (!known) {
        rec["word"] = text(node->head_word);
        rec["cat"] = text(node->lex_cat);
        rec["index"] = node->index;
      }
      out.push_back(rec);
      if (known) {
        break;
      }
    }
    return out;
  }

  json deps(const ccg::Deps& list) {
    if (!list) {
      return nullptr;
    }
    json out = json::array();
    for (const ccg::DepList* node = list.get(); node != nullptr; node = node->next.get()) {
      json rec = json::object();
      const bool known = seen(node, rec);
      if (!known) {
        rec["rel"] = node->rel;
        rec["headWord"] = text(node->head_word);
        rec["headCat"] = text(node->head_cat);
        rec["headIndex"] = node->head_index;
        rec["argWord"] = text(node->arg_word);
        rec["argCat"] = text(node->arg_cat);
        rec["argPos"] = node->arg_pos;
        rec["argIndex"] = node->arg_index;
        rec["extracted"] = node->extracted;
        rec["bounded"] = node->bounded;
        rec["modifier"] = node->modifier;
        rec["dir"] = node->arg_dir;
      }
      out.push_back(rec);
      if (known) {
        break;
      }
    }
    return out;
  }

  std::map<const void*, int> objects_;
  std::map<int, int> ids_;
  std::map<int, int> head_ids_;
};

const std::map<std::string, CoNLLDependency> kStyles{
    {"None", CoNLLDependency::None},
    {"CC_X1___CC_X2", CoNLLDependency::CC_X1___CC_X2},
    {"X1_CC___X1_X2", CoNLLDependency::X1_CC___X1_X2},
    {"X1_CC___CC_X2", CoNLLDependency::X1_CC___CC_X2},
    {"X1_X2___X2_CC", CoNLLDependency::X1_X2___X2_CC},
    {"X2_X1___X2_CC", CoNLLDependency::X2_X1___X2_CC}};

// Replays the derivation steps the Java code was run on: the scripts of CCGcatTest,
// coordination under every dependency style, and random steps. After each step the result
// and the arguments (which the operations modify) must be the same object graphs as in Java.
TEST(CCGcat, DerivationStepsMatchJava) {
  std::map<std::string, CatPtr> values;
  std::string scenario;
  std::map<std::string, int> made_by;
  int failures = 0;
  for (const auto& record : test::read_jsonl(test::golden_dir() / "static" / "ccgcat.jsonl.gz")) {
    if (record.at("scenario") != scenario) {
      scenario = record.at("scenario");
      values.clear();
    }
    const std::string op = record.at("op");
    const std::vector<std::string> args = record.at("args");
    const DepType dep_type = record.at("depType") == "CCG" ? DepType::CCG : DepType::CoNLL;
    const CoNLLDependency style = kStyles.at(record.at("conll").get<std::string>());
    const auto value = [&values](const std::string& name) {
      const auto it = values.find(name);
      return it == values.end() ? CatPtr() : it->second;
    };
    const CatPtr first = op == "lex" ? CatPtr() : value(args.at(0));
    const CatPtr second = op != "lex" && args.size() > 1 ? value(args[1]) : CatPtr();
    CatPtr made;
    std::string status;
    try {
      if (op == "lex") {
        made = CCGcat::lex_cat(args.at(0), args.at(1), std::stoi(args.at(2)));
      } else if (op == "apply") {
        made = CCGcat::apply(first, second);
      } else if (op == "compose") {
        made = CCGcat::compose(first, second);
      } else if (op == "coordinate") {
        made = CCGcat::coordinate(first, second, dep_type, style);
      } else if (op == "conjunction") {
        made = CCGcat::conjunction(first, second, dep_type, style);
      } else if (op == "substitute") {
        made = CCGcat::substitute(first, second, dep_type, style);
      } else if (op == "punctuation") {
        made = CCGcat::punctuation(first, second);
      } else if (op == "typeRaiseTo") {
        made = CCGcat::type_raise_to(first, args[1]);
      } else if (op == "typeChange") {
        made = CCGcat::type_changing_rule(first, args[1]);
      } else if (op == "typeRaise") {
        made = CCGcat::type_raise(first, args[1], args.at(2) == "FW" ? CCGcat::FW : CCGcat::BW);
      } else if (op == "setHeads") {
        first->set_heads(second->heads);
      } else if (op == "setConjHeads") {
        first->set_conj_heads(second->conj_heads);
      } else {
        FAIL() << op;
      }
      status = made || op.starts_with("set") ? "ok" : "null";
    } catch (const ccg::CCGcatError&) {
      status = "exception";
      made = nullptr;
    }
    Dumper dumper;
    json result = dumper.cat(made);
    json indexed = made ? json(dumper.indexed(*made)) : json(nullptr);
    json inputs = json::array();
    if (status != "null" && op != "lex") {
      inputs.push_back(dumper.cat(first));
      if (second) {
        inputs.push_back(dumper.cat(second));
      }
    }
    const std::string where = scenario + ": " + record.at("name").get<std::string>() + " = " + op + " " +
                              record.at("args").dump();
    const bool same = json(status) == record.at("status") && result == record.at("result") &&
                      indexed == record.at("indexed") && inputs == record.at("inputs");
    if (!same && ++failures <= 3) {
      ADD_FAILURE() << where << "\nstatus " << status << " / " << record.at("status") << "\nresult\n"
                    << result.dump() << "\nexpected\n"
                    << record.at("result").dump() << "\nindexed " << indexed << " / " << record.at("indexed")
                    << "\ninputs\n"
                    << inputs.dump() << "\nexpected\n"
                    << record.at("inputs").dump();
    }
    if (made) {
      values[record.at("name").get<std::string>()] = made;
      ++made_by[op];
    }
  }
  EXPECT_EQ(failures, 0);
  EXPECT_GT(made_by["apply"], 150);
  EXPECT_GT(made_by["compose"], 300);
  EXPECT_GT(made_by["coordinate"], 100);
  EXPECT_GT(made_by["substitute"], 2);
}


TEST(CCGcat, ApplicationFillsTheDependency) {
  const CatPtr john = CCGcat::lex_cat("John", "N", 0);
  const CatPtr sleeps = CCGcat::lex_cat("sleeps", "S\\N", 1);
  EXPECT_TRUE(john->is_atomic());
  EXPECT_EQ(sleeps->arg_dir, CCGcat::BW);
  ASSERT_TRUE(sleeps->argument->dependencies);
  EXPECT_FALSE(sleeps->argument->dependencies->arg_word);  // open until the subject arrives
  EXPECT_FALSE(CCGcat::apply(john, sleeps));
  EXPECT_FALSE(CCGcat::apply(sleeps, sleeps));
  const CatPtr sentence = CCGcat::apply(sleeps, john);
  ASSERT_TRUE(sentence);
  EXPECT_EQ(sentence->cat_string, "S");
  EXPECT_EQ(*sentence->heads->head_word, "sleeps");
  const ccg::Deps filled = sentence->filled_dependencies;
  ASSERT_TRUE(filled);
  EXPECT_FALSE(filled->next);
  EXPECT_EQ(*filled->head_word, "sleeps");
  EXPECT_EQ(*filled->head_cat, "S\\N");
  EXPECT_EQ(filled->head_index, 1);
  EXPECT_EQ(*filled->arg_word, "John");
  EXPECT_EQ(filled->arg_index, 0);
  EXPECT_EQ(filled->arg_pos, 1);
  EXPECT_EQ(filled->arg_dir, CCGcat::BW);
  EXPECT_TRUE(filled->is_local());
  EXPECT_FALSE(filled->modifier);
  // The lexical categories are still usable.
  EXPECT_FALSE(sleeps->filled_dependencies);
  EXPECT_FALSE(sleeps->argument->dependencies->arg_word);
}

TEST(CCGcat, ModifiersAndTypeRaising) {
  const CatPtr red = CCGcat::lex_cat("red", "N/N", 0);
  const CatPtr book = CCGcat::lex_cat("book", "N", 1);
  const CatPtr noun = CCGcat::apply(red, book);
  ASSERT_TRUE(noun);
  EXPECT_EQ(*noun->heads->head_word, "book");  // the modified word stays the head
  ASSERT_TRUE(noun->filled_dependencies);
  EXPECT_TRUE(noun->filled_dependencies->modifier);
  EXPECT_EQ(*noun->filled_dependencies->head_word, "red");

  const CatPtr raised = CCGcat::type_raise_to(book, "S/(S\\N)");
  ASSERT_TRUE(raised);
  EXPECT_EQ(raised->cat_string, "S/(S\\N)");
  EXPECT_EQ(raised->argument->argument, book);  // the raised category is part of the result
  EXPECT_EQ(raised->argument->result, raised->result);
  EXPECT_FALSE(CCGcat::type_raise_to(book, "S/S"));
  const CatPtr reads = CCGcat::lex_cat("reads", "(S\\N)/N", 2);
  EXPECT_EQ(reads->cat_string_indexed().substr(0, 4), "(S\\N");
  const CatPtr composed = CCGcat::compose(raised, reads);
  ASSERT_TRUE(composed);
  EXPECT_EQ(composed->cat_string, "S/N");
  ASSERT_TRUE(composed->filled_dependencies);
  EXPECT_EQ(*composed->filled_dependencies->head_word, "reads");
  EXPECT_EQ(*composed->filled_dependencies->arg_word, "book");
  EXPECT_EQ(CCGcat::lex_cat("the", "NP[nb]/N", 0)->cat_string, "NP[nb]/N");
  EXPECT_EQ(CCGcat::apply(CCGcat::lex_cat("the", "NP[nb]/N", 0), book)->cat_string, "NP");
}

TEST(CCGcat, CoordinationStyles) {
  const auto conjoin = [](DepType type, CoNLLDependency style) {
    const CatPtr john = CCGcat::lex_cat("John", "N", 0);
    const CatPtr both = CCGcat::conjunction(CCGcat::lex_cat("Mary", "N", 2), CCGcat::lex_cat("and", "conj", 1),
                                            type, style);
    return CCGcat::coordinate(john, both, type, style);
  };
  // CCG dependencies: both conjuncts are heads, nothing is filled.
  CatPtr both = conjoin(DepType::CCG, CoNLLDependency::None);
  ASSERT_TRUE(both);
  EXPECT_FALSE(both->filled_dependencies);
  ASSERT_TRUE(both->heads->next);
  EXPECT_EQ(*both->heads->head_word, "John");
  EXPECT_EQ(*both->heads->next->head_word, "Mary");
  // John -> and -> Mary
  both = conjoin(DepType::CoNLL, CoNLLDependency::X1_CC___CC_X2);
  EXPECT_EQ(*both->heads->head_word, "John");
  EXPECT_FALSE(both->heads->next);
  EXPECT_EQ(*both->filled_dependencies->head_word, "John");
  EXPECT_EQ(*both->filled_dependencies->arg_word, "and");
  // John <- and -> Mary
  both = conjoin(DepType::CoNLL, CoNLLDependency::CC_X1___CC_X2);
  EXPECT_EQ(*both->heads->head_word, "and");
  EXPECT_EQ(*both->filled_dependencies->arg_word, "John");
  // Mary -> John
  both = conjoin(DepType::CoNLL, CoNLLDependency::X2_X1___X2_CC);
  EXPECT_EQ(*both->heads->head_word, "Mary");
  EXPECT_EQ(*both->filled_dependencies->head_word, "Mary");
  EXPECT_EQ(*both->filled_dependencies->arg_word, "John");
  EXPECT_FALSE(CCGcat::coordinate(CCGcat::lex_cat("John", "N", 0), CCGcat::lex_cat("sleeps", "S\\N", 1),
                                  DepType::CCG, CoNLLDependency::None));
  // Where Java follows a null reference
  EXPECT_THROW(static_cast<void>(CCGcat::apply(nullptr, both)), ccg::CCGcatError);
  EXPECT_THROW(both->set_conj_heads(nullptr), ccg::CCGcatError);
}

TEST(Dependencies, HeadWordLists) {
  const ccg::HeadWords list = ccg::HeadWordList::make("This", "NP", 0);
  list->append(ccg::HeadWordList::make("is", "(S\\NP)/NP", 1));
  const ccg::HeadWords duplicate = ccg::copy(list);
  duplicate->append(ccg::HeadWordList::make("copied", "N", 2));
  EXPECT_FALSE(list->next->next);  // the copy shares nothing
  ASSERT_TRUE(duplicate->next->next);
  EXPECT_EQ(*duplicate->next->next->head_word, "copied");
  list->append(duplicate);
  int length = 0;
  for (const ccg::HeadWordList* node = list.get(); node != nullptr; node = node->next.get()) {
    ++length;
  }
  EXPECT_EQ(length, 5);
  EXPECT_NE(list->next->next, duplicate);  // appended as a copy
  EXPECT_THROW(static_cast<void>(ccg::copy(ccg::HeadWords())), ccg::CCGcatError);
}

TEST(Dependencies, DepLists) {
  const ccg::HeadWords head = ccg::HeadWordList::make("eats", "(S\\N)/N", 1);
  const ccg::HeadWords word = ccg::HeadWordList::make("soup", "N", 2);
  const ccg::Deps open = ccg::DepList::make("arg", head.get(), nullptr, 1, CCGcat::BW, false);
  const ccg::Deps filled = ccg::DepList::make("arg", head.get(), word.get(), 2, CCGcat::FW, false);
  EXPECT_EQ(open->arg_index, -1);
  EXPECT_FALSE(open->arg_word);
  EXPECT_EQ(*filled->arg_cat, "N");
  const ccg::Deps list = ccg::copy(filled);
  list->append(open);  // links the list itself
  EXPECT_EQ(list->next, open);
  const ccg::Deps duplicate = ccg::copy(list);
  EXPECT_NE(duplicate->next, open);
  duplicate->set_to_extracted_unbounded();
  EXPECT_TRUE(duplicate->next->extracted);
  EXPECT_FALSE(duplicate->next->bounded);
  EXPECT_TRUE(list->is_local());
  duplicate->set_to_extracted_bounded();
  EXPECT_FALSE(duplicate->bounded);  // "bounded" only marks them as extracted
  const ccg::Deps unfilled = ccg::copy_unfilled(list);
  ASSERT_TRUE(unfilled);
  EXPECT_NE(unfilled, open);
  EXPECT_FALSE(unfilled->arg_word);
  EXPECT_FALSE(ccg::copy_unfilled(filled));
  EXPECT_TRUE(list->contains_dependency(2));
  EXPECT_FALSE(list->contains_dependency(5));

  ccg::DepRelTable table(3, std::vector<std::optional<ccg::DepRel>>(3));
  ccg::add_dependency(table, *filled);
  ASSERT_TRUE(table[2][1]);
  EXPECT_EQ(*table[2][1]->cat, "(S\\N)/N");
  EXPECT_EQ(table[2][1]->slot, 2);
  ccg::DepRelTable other(3, std::vector<std::optional<ccg::DepRel>>(3));
  ccg::copy_dep_rel(other, table);
  EXPECT_TRUE(other[2][1]);
  EXPECT_FALSE(other[1][2]);
  ccg::copy_dep_rel(other, {});
  EXPECT_THROW(ccg::add_dependency(table, *open), ccg::CCGcatError);
}

}  // namespace
