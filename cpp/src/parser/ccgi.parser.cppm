module;

#include "ccgi/parser/dependencies.hpp"
#include "ccgi/parser/induction_parser.hpp"

export module ccgi.parser;

export namespace ccgi::parser {
using ::ccgi::parser::BackPointer;
using ::ccgi::parser::Cell;
using ::ccgi::parser::Chart;
using ::ccgi::parser::ChartItem;
using ::ccgi::parser::Charts;
using ::ccgi::parser::ContextBuilder;
using ::ccgi::parser::InductionParser;
using ::ccgi::parser::Punctuation;
using ::ccgi::parser::Tree;
using ::ccgi::parser::ccg_dependencies;
using ::ccgi::parser::collect_dependencies;
using ::ccgi::parser::compute_conll_heads;
using ::ccgi::parser::conll_dependencies;
using ::ccgi::parser::feature_structure;
using ::ccgi::parser::induce_from_trees;
using ::ccgi::parser::max_projection_punctuation;
using ::ccgi::parser::parse_corpus;
using ::ccgi::parser::to_string;
using ::ccgi::parser::tree_from_auto;
}
