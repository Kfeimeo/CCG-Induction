#include "ccgi/ccg/category.hpp"

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "golden.hpp"

namespace {

using namespace ccgi;
using ccg::Atoms;
using ccg::Category;
using ccg::Direction;

const Category N(ccg::atom::N);
const Category S(ccg::atom::S);
const Category PP(ccg::atom::PP);

std::string describe(const std::optional<Category>& cat, const Atoms& atoms) {
  if (!cat) {
    return "null";
  }
  return cat->to_string(atoms) + " " + std::to_string(cat->hash_code()) + " " + (cat->modifier ? "true" : "false") +
         " " + std::to_string(cat->composition_arity);
}

std::string text_or_null(const nlohmann::json& value) { return value.is_null() ? "null" : value.get<std::string>(); }

// Reading, printing, hashing and comparing against the Java implementation.
// The strings are read in file order with a fresh atom table, like the JVM
// that wrote the file, so feature atoms get the same ids.
TEST(Category, MatchesJavaOnTheGoldenCases) {
  Atoms atoms;
  std::vector<Category> cats;
  int parsed = 0;
  int texts = 0;
  std::size_t pair_index = 0;
  for (const auto& record : test::read_jsonl(test::golden_dir() / "static" / "cats.jsonl.gz")) {
    const std::string kind = record.at("kind");
    if (kind == "parse") {
      const std::string in = record.at("in");
      std::string status = "ok";
      std::optional<Category> cat;
      try {
        cat = ccg::parse_category(in, atoms);
        if (!cat) {
          status = "null";
        }
      } catch (const ccg::CategoryError&) {
        status = "exception";
      }
      EXPECT_EQ(status, record.at("status").get<std::string>()) << in;
      if (!cat || record.at("status") != "ok") {
        continue;
      }
      ++parsed;
      cats.push_back(*cat);
      EXPECT_EQ(cat->to_string(atoms), record.at("string").get<std::string>()) << in;
      EXPECT_EQ(cat->hash_code(), record.at("hash").get<int>()) << in;
      EXPECT_EQ(cat->arity(), record.at("arity").get<int>()) << in;
      EXPECT_EQ(cat->modifier, record.at("modifier").get<bool>()) << in;
      EXPECT_EQ(cat->has_conj, record.at("hasConj").get<bool>()) << in;
      EXPECT_EQ(cat->has_feat(), record.at("hasFeat").get<bool>()) << in;
      EXPECT_EQ(cat->feature.valid() ? atoms.name(cat->feature) : "null", text_or_null(record.at("feature"))) << in;
      EXPECT_EQ(ccg::is_atomic(*cat), record.at("atomic").get<bool>()) << in;
      EXPECT_EQ(cat->depth(), record.at("depth").get<int>()) << in;
      EXPECT_EQ(cat->number_of_arguments(), record.at("numberOfArguments").get<int>()) << in;
      EXPECT_EQ(cat->number_of_nominal_arguments(), record.at("numberOfNomArguments").get<int>()) << in;
      std::vector<std::string> arguments;
      for (int i = 1; i <= cat->number_of_arguments(); ++i) {
        arguments.push_back(cat->argument(i).to_string(atoms) + " " + (cat->argument_is_modifier(i) ? "true" : "false"));
      }
      EXPECT_EQ(arguments, record.at("arguments").get<std::vector<std::string>>()) << in;
    } else if (kind == "text") {
      const std::string in = record.at("in");
      ++texts;
      EXPECT_EQ(ccg::simplify_ccg(in), record.at("simplify").get<std::string>()) << in;
      EXPECT_EQ(ccg::drop_arg_no_feats(in), record.at("dropArgNoFeats").get<std::string>()) << in;
      EXPECT_EQ(ccg::no_feats(in), record.at("noFeats").get<std::string>()) << in;
      EXPECT_EQ(ccg::clean_semantics_from_category(in), record.at("cleanSemantics").get<std::string>()) << in;
    } else {
      ASSERT_EQ(kind, "pairs");
      ASSERT_LT(pair_index, cats.size());
      const Category& left = cats[pair_index++];
      const std::string name = left.to_string(atoms);
      ASSERT_EQ(name, record.at("left").get<std::string>());
      std::string equal, no_conj, soft, soft_np, soft_no_conj;
      const auto& compositions = record.at("compositions");
      std::size_t next = 0;
      for (const Category& right : cats) {
        equal += left == right ? '1' : '0';
        // Consistency of the order with equality
        EXPECT_EQ(left == right, !(left < right) && !(right < left));
        no_conj += left.equals_without_conj(right) ? '1' : '0';
        soft += ccg::soft_equality(&left, &right) ? '1' : '0';
        soft_np += ccg::soft_np_equality(&left, &right) ? '1' : '0';
        soft_no_conj += ccg::soft_equality_no_conj(left, right) ? '1' : '0';
        for (const bool supervised : {false, true}) {
          const auto fw = ccg::generalized_composition(left, right, true, 1, 100, supervised);
          const auto bw = ccg::generalized_composition(left, right, false, 1, 100, supervised);
          if (!fw && !bw) {
            continue;
          }
          const std::string where = name + " + " + right.to_string(atoms) + (supervised ? " (soft)" : "");
          ASSERT_LT(next, compositions.size()) << where;
          const auto& expected = compositions[next++];
          EXPECT_EQ(right.to_string(atoms), expected.at("right").get<std::string>()) << where;
          EXPECT_EQ(supervised ? "Supervised" : "B2", expected.at("action").get<std::string>()) << where;
          EXPECT_EQ(describe(fw, atoms), text_or_null(expected.at("fw"))) << where;
          EXPECT_EQ(describe(bw, atoms), text_or_null(expected.at("bw"))) << where;
        }
      }
      EXPECT_EQ(next, compositions.size()) << name;
      EXPECT_EQ(equal, record.at("equal").get<std::string>()) << name;
      EXPECT_EQ(no_conj, record.at("equalWithoutConj").get<std::string>()) << name;
      EXPECT_EQ(soft, record.at("soft").get<std::string>()) << name;
      EXPECT_EQ(soft_np, record.at("softNP").get<std::string>()) << name;
      EXPECT_EQ(soft_no_conj, record.at("softNoConj").get<std::string>()) << name;
    }
  }
  EXPECT_GT(parsed, 70);
  EXPECT_GT(texts, 90);
  EXPECT_EQ(pair_index, cats.size());
}

TEST(Category, ToString) {
  Atoms atoms;
  Category s_b_n = S.backward(N);
  s_b_n.feature = ccg::atom::conj;
  EXPECT_EQ(s_b_n.to_string(atoms), "S\\N[conj]");
  Category inner = S.backward(N);
  inner.feature = ccg::atom::conj;
  EXPECT_EQ(inner.forward(N).to_string(atoms), "(S\\N[conj])/N");
  Category s_f_s = S.forward(S);
  EXPECT_EQ(s_f_s.to_string(atoms), "S/S");
  s_f_s.modifier = true;
  EXPECT_EQ(s_f_s.to_string(atoms), "S/.S");
  Category conj = N;
  conj.has_conj = true;
  EXPECT_EQ(conj.to_string(atoms), "N[conj]");
  EXPECT_EQ(ccg::to_string(Direction::None), "|");
}

TEST(Category, Parse) {
  Atoms atoms;
  const auto parse = [&atoms](std::string_view text) { return ccg::parse_category(text, atoms); };
  Category modifier = S.forward(S);
  modifier.modifier = true;
  EXPECT_EQ(parse("S/S"), modifier);  // X/X reads as a modifier
  const Category s_b_n = S.backward(N);
  EXPECT_EQ(parse("((S\\N)/(S\\N))/N"), s_b_n.forward(s_b_n).forward(N));  // control verb, not a modifier
  EXPECT_EQ(parse("(S\\N)\\(S\\N)"), s_b_n.backward(s_b_n));               // modal, not a modifier
  EXPECT_EQ(parse("(S\\N)/N"), s_b_n.forward(N));
  EXPECT_EQ(parse("(S\\N)/PP"), s_b_n.forward(PP));
  EXPECT_FALSE(parse("X/X"));  // unknown atom
  EXPECT_FALSE(parse("N|N"));  // unknown slash
  Category with_conj = s_b_n;
  with_conj.has_conj = true;
  EXPECT_EQ(parse("S\\N[conj]"), with_conj);

  // Features attach to atoms; unknown ones are learnt.
  const ccg::Atom dcl = atoms.intern("dcl");
  Category s_dcl = S;
  s_dcl.feature = dcl;
  EXPECT_EQ(parse("(S[dcl]\\NP)/S[dcl]"), s_dcl.backward(Category(ccg::atom::NP)).forward(s_dcl));
  Category n_y = N;
  n_y.feature = atoms.intern("Y");
  EXPECT_EQ(parse("S\\N[Y]"), S.backward(n_y));
  // Only [conj] attaches to a complex category: the text reads back differently.
  Category whole = s_b_n;
  whole.feature = atoms.intern("Y");
  const auto reread = parse(whole.to_string(atoms));
  ASSERT_TRUE(reread);
  EXPECT_EQ(reread->to_string(atoms), whole.to_string(atoms));
  EXPECT_NE(*reread, whole);

  EXPECT_THROW(static_cast<void>(parse("")), ccg::CategoryError);
  EXPECT_THROW(static_cast<void>(parse("S/")), ccg::CategoryError);
  EXPECT_EQ(parse("(S[dcl]\\NP~SB)/NP"), parse("(S[dcl]\\NP)/NP"));
}

TEST(Category, GeneralizedComposition) {
  Category s_f_s = S.forward(S);
  s_f_s.modifier = true;
  const Category s_b_n = S.backward(N);
  const Category transitive = s_b_n.forward(N);
  const Category control = s_b_n.forward(s_b_n).forward(N);
  EXPECT_FALSE(ccg::generalized_composition(s_f_s, s_b_n, true, 0, 0, false));  // B0
  EXPECT_EQ(ccg::generalized_composition(s_f_s, s_b_n, true, 0, 1, false), s_b_n);
  EXPECT_EQ(ccg::generalized_composition(s_f_s, s_f_s, true, 0, 1, false), s_f_s);  // modifiers give a modifier
  const auto b2 = ccg::generalized_composition(s_f_s, transitive, true, 0, 2, false);
  EXPECT_EQ(b2, transitive);
  EXPECT_EQ(b2->composition_arity, 2);
  EXPECT_FALSE(ccg::generalized_composition(s_f_s, transitive, true, 0, 1, false));
  EXPECT_EQ(ccg::generalized_composition(s_b_n.forward(s_b_n), control, true, 0, 2, false), control);
  // Backward: Y\Z X\Y
  Category s_b_s = S.backward(S);
  s_b_s.modifier = true;
  EXPECT_EQ(ccg::generalized_composition(s_b_n, s_b_s, false, 0, 1, false), s_b_n);
  EXPECT_FALSE(ccg::generalized_composition(N, s_b_s, false, 0, 1, false));
}

TEST(Category, ValueSemantics) {
  const Category base = S.backward(N);
  Category copy = base;
  copy.modifier = true;
  copy.has_conj = true;
  EXPECT_FALSE(base.modifier);
  EXPECT_NE(base, copy);
  EXPECT_NE(base.hash_code(), copy.hash_code());
  copy.modifier = false;
  EXPECT_NE(base.without_features(), copy.without_features());  // [conj] is not a feature
  copy.has_conj = false;
  EXPECT_EQ(base.without_features(), copy.without_features().without_features());
  copy.has_conj = true;
  EXPECT_TRUE(copy.without_features().has_conj);
  EXPECT_THROW(static_cast<void>(N.result()), ccg::CategoryError);
  EXPECT_THROW(static_cast<void>(base.argument(3)), ccg::CategoryError);
  EXPECT_EQ(base.argument(1), N);
  EXPECT_EQ(base.id(), static_cast<std::int64_t>(base.hash_code()));
}

TEST(Category, Predicates) {
  EXPECT_TRUE(ccg::is_n(N));
  Category n_conj = N;
  n_conj.has_conj = true;
  EXPECT_FALSE(ccg::is_n(n_conj));
  EXPECT_FALSE(ccg::is_n(nullptr));
  EXPECT_TRUE(ccg::is_np(Category(ccg::atom::NP)));
  EXPECT_TRUE(ccg::is_atomic(Category(ccg::atom::conj)));
  EXPECT_FALSE(ccg::is_atomic(Category(ccg::atom::COMMA)));
  EXPECT_FALSE(ccg::is_atomic(S.forward(N)));
  EXPECT_TRUE(ccg::soft_equality(nullptr, nullptr));
  EXPECT_FALSE(ccg::soft_equality(&N, nullptr));
  const Category np(ccg::atom::NP);
  EXPECT_TRUE(ccg::soft_equality(&N, &np));
  EXPECT_FALSE(ccg::soft_np_equality(&S, &np));
}

TEST(Atoms, Table) {
  Atoms atoms;
  EXPECT_EQ(atoms.size(), 17u);
  EXPECT_EQ(atoms.name(ccg::atom::N), "N");
  EXPECT_EQ(atoms.name(ccg::atom::TOP), "TOP");
  EXPECT_EQ(atoms.find("conj"), ccg::atom::conj);
  EXPECT_FALSE(atoms.find("dcl"));
  const ccg::Atom dcl = atoms.intern("dcl");
  EXPECT_EQ(dcl.id(), 17);
  EXPECT_EQ(atoms.intern("dcl"), dcl);
  EXPECT_FALSE(atoms.is_punctuation(ccg::atom::COMMA));
  atoms.add_punctuation(ccg::atom::COMMA);
  atoms.add_punctuation(ccg::atom::COMMA);
  EXPECT_TRUE(atoms.is_punctuation(ccg::atom::COMMA));
  EXPECT_EQ(atoms.punctuation().size(), 1u);
  EXPECT_FALSE(atoms.is_punctuation(ccg::Atom()));
  const Atoms copy = atoms;
  EXPECT_EQ(copy.find("dcl"), dcl);
  EXPECT_THROW(static_cast<void>(atoms.name(ccg::Atom(99))), std::out_of_range);
  EXPECT_TRUE(ccg::top_can_generate(ccg::atom::S));
  EXPECT_FALSE(ccg::top_can_generate(ccg::atom::PP));
}

TEST(CategoryText, Rewrites) {
  EXPECT_EQ(ccg::simplify_ccg("(S[dcl]\\NP)/(S[to]\\NP)"), "(S\\N)/S");
  EXPECT_EQ(ccg::drop_arg_no_feats("(S[dcl]\\NP)/(S[to]\\NP)"), "(S\\N)/(S\\N)");
  EXPECT_EQ(ccg::drop_arg_no_feats("(S\\NP)/(S\\NP)"), "S/S");
  EXPECT_EQ(ccg::no_feats("(S[dcl]\\NP)/(S[to]\\NP)"), "(S\\N)/(S\\N)");
  EXPECT_EQ(ccg::no_feats("(S\\NP)/(S\\NP)"), "(S\\N)/(S\\N)");
  EXPECT_EQ(ccg::clean_semantics_from_category("((S[to]{_}\\NP{Z}<1>){_}/(S[b]{Y}<2>\\NP{Z*}){Y}){_}"),
            "(S[to]\\N)/(S[b]\\N)");
  EXPECT_EQ(ccg::clean_semantics_from_category("((S[X]{_}\\NP{Z}<1>){_}/(S[X]{Y}<2>\\NP{Z*}){Y}){_}"),
            "(S\\N)/(S\\N)");
  EXPECT_THROW(static_cast<void>(ccg::clean_semantics_from_category("")), ccg::CategoryError);
}

}  // namespace
