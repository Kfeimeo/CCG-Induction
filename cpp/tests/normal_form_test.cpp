#include "ccgi/grammar/normal_form.hpp"

#include <gtest/gtest.h>

#include <map>
#include <string>

#include "golden.hpp"

namespace {

using namespace ccgi;
using config::Action;
using config::NormalForm;
using grammar::RuleType;

const std::map<std::string, NormalForm> kForms{{"Full", NormalForm::Full},
                                               {"Full_noPunct", NormalForm::Full_noPunct},
                                               {"Eisner", NormalForm::Eisner},
                                               {"Eisner_Orig", NormalForm::Eisner_Orig},
                                               {"None", NormalForm::None}};

// The complete truth tables of the Java filters: every normal form, every
// combination of rule types and composition arities 0 to 3.
TEST(NormalForm, TruthTablesMatchJava) {
  int unary = 0;
  int binary = 0;
  for (const auto& record : test::read_jsonl(test::golden_dir() / "static" / "nf.jsonl.gz")) {
    const NormalForm form = kForms.at(record.at("form").get<std::string>());
    const std::string expected = record.at("bits");
    std::string actual;
    if (record.at("kind") == "unary") {
      ++unary;
      for (int previous = 0; previous < grammar::kRuleTypeCount; ++previous) {
        for (int current = 0; current < grammar::kRuleTypeCount; ++current) {
          actual += grammar::unary_normal_form(form, static_cast<RuleType>(previous), static_cast<RuleType>(current))
                        ? '1'
                        : '0';
        }
      }
    } else {
      ++binary;
      const auto parent = grammar::rule_type_from_string(record.at("parent").get<std::string>());
      ASSERT_TRUE(parent);
      for (int b = 0; b < grammar::kRuleTypeCount; ++b) {
        for (int c = 0; c < grammar::kRuleTypeCount; ++c) {
          for (int aa = 0; aa < 4; ++aa) {
            for (int ba = 0; ba < 4; ++ba) {
              for (int ca = 0; ca < 4; ++ca) {
                actual += grammar::binary_normal_form(form, *parent, aa, static_cast<RuleType>(b), ba,
                                                      static_cast<RuleType>(c), ca)
                              ? '1'
                              : '0';
              }
            }
          }
        }
      }
    }
    EXPECT_TRUE(actual == expected) << record.at("form") << " " << record.at("kind") << " "
                                    << record.value("parent", "");
  }
  EXPECT_EQ(unary, 5);
  EXPECT_EQ(binary, 5 * grammar::kRuleTypeCount);
}

TEST(NormalForm, Examples) {
  // X/Y Y/Z -> X/Z followed by application to Z is redundant with applying Y/Z first.
  EXPECT_FALSE(grammar::binary_normal_form(NormalForm::Full, RuleType::FW_APPLY, 0, RuleType::FW_COMPOSE, 1,
                                           RuleType::PRODUCTION, 0));
  EXPECT_TRUE(grammar::binary_normal_form(NormalForm::None, RuleType::FW_APPLY, 0, RuleType::FW_COMPOSE, 1,
                                          RuleType::PRODUCTION, 0));
  // Type-raised categories do not apply.
  EXPECT_FALSE(grammar::binary_normal_form(NormalForm::Full, RuleType::FW_APPLY, 0, RuleType::FW_TYPERAISE, 0,
                                           RuleType::PRODUCTION, 0));
  EXPECT_TRUE(grammar::binary_normal_form(NormalForm::Eisner, RuleType::FW_APPLY, 0, RuleType::FW_TYPERAISE, 0,
                                          RuleType::PRODUCTION, 0));
  // The result of coordination is not type-raised.
  EXPECT_FALSE(grammar::unary_normal_form(NormalForm::Full, RuleType::BW_CONJOIN, RuleType::FW_TYPERAISE));
  EXPECT_TRUE(grammar::unary_normal_form(NormalForm::Eisner, RuleType::BW_CONJOIN, RuleType::FW_TYPERAISE));
}

TEST(NormalForm, ParsingPower) {
  using grammar::within_parsing_power;
  const RuleType lex = RuleType::PRODUCTION;
  EXPECT_FALSE(within_parsing_power(Action::B2, RuleType::FW_TYPERAISE, false, lex, false, RuleType::FW_APPLY));
  EXPECT_TRUE(within_parsing_power(Action::B2, lex, false, lex, false, RuleType::FW_APPLY));
  EXPECT_FALSE(within_parsing_power(Action::B2, lex, false, RuleType::BW_TYPERAISE, false, RuleType::BW_APPLY));
  // Unrestricted actions compose anything.
  EXPECT_TRUE(within_parsing_power(Action::B2, lex, false, lex, true, RuleType::FW_COMPOSE));
  // Restricted ones need a modifier or type-raised primary functor and a non-modifier secondary.
  EXPECT_FALSE(within_parsing_power(Action::B2ModTR, lex, false, lex, false, RuleType::FW_COMPOSE));
  EXPECT_TRUE(within_parsing_power(Action::B2ModTR, lex, true, lex, false, RuleType::FW_COMPOSE));
  EXPECT_TRUE(within_parsing_power(Action::B1ModTR, RuleType::FW_TYPERAISE, false, lex, false, RuleType::FW_2_COMPOSE));
  EXPECT_FALSE(within_parsing_power(Action::B3Mod_B2TR_B0Else, lex, true, lex, true, RuleType::FW_XCOMPOSE));
  EXPECT_TRUE(within_parsing_power(Action::B3Mod_B2TR_B0Else, lex, false, lex, true, RuleType::BW_COMPOSE));
  EXPECT_FALSE(within_parsing_power(Action::B3Mod_B2TR_B0Else, lex, true, lex, true, RuleType::BW_3_COMPOSE));
  EXPECT_TRUE(within_parsing_power(Action::B2ModTR, lex, false, lex, false, RuleType::FW_5_COMPOSE));
  EXPECT_TRUE(within_parsing_power(Action::B2ModTR, lex, false, lex, false, RuleType::FW_PUNCT));
}

TEST(Rule, NamesAndOrder) {
  EXPECT_EQ(grammar::to_string(RuleType::BW_PUNCT), "BW_PUNCT");
  EXPECT_EQ(grammar::to_string(RuleType::NULL_RULE), "NULL");
  EXPECT_EQ(grammar::to_string(RuleType::FW_SUBSTITUTION), "FW_SUBSTITUTION");
  EXPECT_EQ(static_cast<int>(RuleType::FW_SUBSTITUTION), grammar::kRuleTypeCount - 1);
  EXPECT_EQ(grammar::kRuleTypeCount, 28);
  for (int i = 0; i < grammar::kRuleTypeCount; ++i) {
    EXPECT_EQ(grammar::rule_type_from_string(grammar::to_string(static_cast<RuleType>(i))), static_cast<RuleType>(i));
  }
  EXPECT_FALSE(grammar::rule_type_from_string("nope"));
  using grammar::Valid;
  EXPECT_EQ(grammar::stronger(Valid::Unknown, Valid::Unused), Valid::Unused);
  EXPECT_EQ(grammar::stronger(Valid::Invalid, Valid::Unused), Valid::Invalid);
  EXPECT_EQ(grammar::stronger(Valid::Invalid, Valid::Valid), Valid::Valid);
  EXPECT_EQ(grammar::stronger(Valid::Unknown, Valid::Unknown), Valid::Unknown);
  const grammar::Rule unary = grammar::Rule::unary(1, 2, RuleType::PRODUCTION);
  const grammar::Rule binary = grammar::Rule::binary(1, 2, 3, RuleType::FW_APPLY, 0, grammar::RuleDirection::Left);
  EXPECT_FALSE(unary.is_binary());
  EXPECT_TRUE(binary.is_binary());
  EXPECT_NE(unary, binary);
  EXPECT_EQ(grammar::to_string(binary.head), "Left");
}

}  // namespace
