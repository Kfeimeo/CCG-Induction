#include "ccgi/config/configuration.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <format>
#include <thread>
#include <utility>

#include <nlohmann/json.hpp>

#include "ccgi/io/text_file.hpp"
#include "ccgi/math/log.hpp"
#include "ccgi/util/java_text.hpp"

namespace ccgi::config {

namespace {

using util::java_parse_boolean;
using util::java_parse_double;
using util::java_parse_int;

// manualLexicon: {"word": ["category", ...], ...}. Words are told apart without regard to case.
std::map<std::string, std::vector<std::string>> read_manual_lexicon(const std::string& path) {
  std::map<std::string, std::vector<std::string>> entries;
  if (path.empty()) {
    return entries;
  }
  std::ifstream file(path);
  if (!file) {
    throw ConfigurationError("cannot read the manual lexicon " + path);
  }
  nlohmann::json object;
  try {
    object = nlohmann::json::parse(file);
  } catch (const nlohmann::json::exception& e) {
    throw ConfigurationError("manual lexicon " + path + ": " + e.what());
  }
  if (!object.is_object()) {
    throw ConfigurationError("manual lexicon " + path + ": not an object of words");
  }
  for (const auto& [word, categories] : object.items()) {
    if (!categories.is_array()) {
      throw ConfigurationError("manual lexicon " + path + ": no list of categories for " + word);
    }
    if (categories.empty()) {
      throw ConfigurationError("Empty categories for " + word);
    }
    std::vector<std::string> names;
    for (const nlohmann::json& category : categories) {
      if (!category.is_string()) {
        throw ConfigurationError("manual lexicon " + path + ": a category of " + word + " is not a string");
      }
      names.push_back(category.get<std::string>());
    }
    const std::string key = util::java_to_lower(word);
    if (!entries.emplace(key, std::move(names)).second) {
      throw ConfigurationError("Duplicate word " + key);
    }
  }
  return entries;
}

template <typename E, std::size_t N>
using Names = std::array<std::pair<E, std::string_view>, N>;

#define CCGI_NAME(Enum, value) std::pair{Enum::value, std::string_view{#value}}

constexpr Names<Action, 36> kActions{{
    CCGI_NAME(Action, MergeTrainTest), CCGI_NAME(Action, I), CCGI_NAME(Action, IOneToken), CCGI_NAME(Action, ITr),
    CCGI_NAME(Action, InduceTags), CCGI_NAME(Action, LoadLexicon), CCGI_NAME(Action, BW),
    CCGI_NAME(Action, readTrainingFiles), CCGI_NAME(Action, B0), CCGI_NAME(Action, B1), CCGI_NAME(Action, B1Mod),
    CCGI_NAME(Action, B1ModTR), CCGI_NAME(Action, B2), CCGI_NAME(Action, B2Mod), CCGI_NAME(Action, B2ModTR),
    CCGI_NAME(Action, B3Mod_B2TR_B0Else), CCGI_NAME(Action, Supervised), CCGI_NAME(Action, SupervisedTest),
    CCGI_NAME(Action, IO), CCGI_NAME(Action, Test), CCGI_NAME(Action, PrintModel), CCGI_NAME(Action, lexicalize),
    CCGI_NAME(Action, GrowTrainingSet), CCGI_NAME(Action, PruneLexicon), CCGI_NAME(Action, RemapTags),
    CCGI_NAME(Action, TrimDistributions), CCGI_NAME(Action, PCFGModel), CCGI_NAME(Action, AAAI12Model),
    CCGI_NAME(Action, ArgumentModel), CCGI_NAME(Action, HDPArgumentModel),
    CCGI_NAME(Action, HDPArgumentModelBabySRLSupervised), CCGI_NAME(Action, Save), CCGI_NAME(Action, Viterbi),
    CCGI_NAME(Action, LoadWeightedLexicon), CCGI_NAME(Action, Load), CCGI_NAME(Action, readTypeChanging),
}};
constexpr Names<Training, 3> kTrainings{{
    CCGI_NAME(Training, induction), CCGI_NAME(Training, supervised), CCGI_NAME(Training, tagInduction)}};
constexpr Names<NormalForm, 5> kNormalForms{{
    CCGI_NAME(NormalForm, Full), CCGI_NAME(NormalForm, Full_noPunct), CCGI_NAME(NormalForm, Eisner),
    CCGI_NAME(NormalForm, Eisner_Orig), CCGI_NAME(NormalForm, None)}};
constexpr Names<TagType, 5> kTagTypes{{
    CCGI_NAME(TagType, Coarse), CCGI_NAME(TagType, Fine), CCGI_NAME(TagType, Universal),
    CCGI_NAME(TagType, Induced), CCGI_NAME(TagType, Custom)}};
constexpr Names<AutoType, 2> kAutoTypes{{CCGI_NAME(AutoType, CCGBANK), CCGI_NAME(AutoType, CANDC)}};
constexpr Names<CoNLLDependency, 6> kCoNLLDependencies{{
    CCGI_NAME(CoNLLDependency, None), CCGI_NAME(CoNLLDependency, CC_X1___CC_X2),
    CCGI_NAME(CoNLLDependency, X1_CC___X1_X2), CCGI_NAME(CoNLLDependency, X1_CC___CC_X2),
    CCGI_NAME(CoNLLDependency, X1_X2___X2_CC), CCGI_NAME(CoNLLDependency, X2_X1___X2_CC)}};
constexpr Names<AutoConversion, 3> kAutoConversions{{
    CCGI_NAME(AutoConversion, PARG), CCGI_NAME(AutoConversion, CONLL), CCGI_NAME(AutoConversion, TEX)}};
constexpr Names<IOBackend, 4> kIOBackends{{CCGI_NAME(IOBackend, cpu), CCGI_NAME(IOBackend, cuda),
                                           CCGI_NAME(IOBackend, reference), CCGI_NAME(IOBackend, recursive)}};

#undef CCGI_NAME

template <typename E, std::size_t N>
std::string_view name_of(const Names<E, N>& names, E value) {
  for (const auto& [candidate, name] : names) {
    if (candidate == value) {
      return name;
    }
  }
  return "?";
}

template <typename E, std::size_t N>
E parse_enum(const Names<E, N>& names, std::string_view text, std::string_view what) {
  for (const auto& [value, name] : names) {
    if (name == text) {
      return value;
    }
  }
  throw ConfigurationError(std::format("\"{}\" is not a valid {}", text, what));
}

std::string ascii_lower(std::string_view text) {
  std::string out(text);
  std::transform(out.begin(), out.end(), out.begin(),
                 [](unsigned char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : static_cast<char>(c); });
  return out;
}

// "[a,b]" or "a,b" -> fields, as the Java code splits list settings.
std::vector<std::string> parse_list(std::string_view value) {
  if (!value.empty() && value.front() == '[') {
    value = value.size() >= 2 ? value.substr(1, value.size() - 2) : std::string_view{};
  }
  return util::java_split(value, ",");
}

std::string show(bool value) { return value ? "true" : "false"; }
std::string show(int value) { return std::to_string(value); }
std::string show(double value) { return util::java_double_to_string(value); }
std::string show(const std::optional<std::string>& value) { return value ? *value : "null"; }

}  // namespace

std::string_view to_string(Action value) { return name_of(kActions, value); }
std::string_view to_string(Training value) { return name_of(kTrainings, value); }
std::string_view to_string(NormalForm value) { return name_of(kNormalForms, value); }
std::string_view to_string(TagType value) { return name_of(kTagTypes, value); }
std::string_view to_string(AutoType value) { return name_of(kAutoTypes, value); }
std::string_view to_string(CoNLLDependency value) { return name_of(kCoNLLDependencies, value); }
std::string_view to_string(AutoConversion value) { return name_of(kAutoConversions, value); }
std::string_view to_string(IOBackend value) { return name_of(kIOBackends, value); }

int Configuration::default_thread_count() {
  return static_cast<int>(std::min(100u, std::max(1u, std::thread::hardware_concurrency())));
}

double Configuration::log_discount() const { return std::log(discount); }
double Configuration::soft_bracket_weighting_log() const { return std::log(soft_bracket_weighting); }
double Configuration::soft_bracket_weighting_penalty_log() const { return std::log(1.0 - soft_bracket_weighting); }
double Configuration::large_rule() const { return math::log::subtract(math::log::kOne, small_rule); }

Configuration Configuration::from_file(const std::filesystem::path& file) {
  std::vector<std::string> lines;
  if (!std::filesystem::exists(file)) {
    throw ConfigurationError("Config File not found!");
  }
  try {
    lines = io::read_lines(file);
  } catch (const std::exception& e) {
    throw ConfigurationError(e.what());
  }
  Configuration configuration;
  for (const std::string& line : lines) {
    if (line.empty() || line.front() == '#') {
      continue;
    }
    const std::vector<std::string> before_comment = util::java_split(line, "#");
    if (before_comment.empty()) {
      continue;
    }
    const std::vector<std::string> pair = util::java_split(util::java_trim(before_comment[0]), "=", 2);
    if (pair.size() > 1) {
      configuration.set(pair[0], pair[1]);
    }
  }
  return configuration;
}

Configuration Configuration::from_arguments(std::span<const std::string> arguments) {
  if (arguments.empty()) {
    throw ConfigurationError("no configuration file given");
  }
  Configuration configuration = from_file(arguments[0]);
  if (arguments.size() > 1) {
    for (const std::string& argument : arguments) {
      const std::vector<std::string> pair = util::java_split(argument, "=", 2);
      if (pair.size() == 2) {
        configuration.set(pair[0], pair[1]);
      }
    }
  }
  return configuration;
}

void Configuration::set(std::string_view name, std::string_view value) {
  const std::string key = ascii_lower(name);
  const std::string text(value);
  try {
    if (key == "bmmmclusters") bmmm_clusters = text;
    else if (key == "api_key") api_key = text;
    else if (key == "threshold") threshold = java_parse_double(value);
    else if (key == "viterbi") viterbi = java_parse_boolean(value);
    else if (key == "trainfile") train_files = parse_list(value);
    else if (key == "testfile") test_files = parse_list(value);
    else if (key == "maxitr") max_iterations = java_parse_int(value);
    else if (key == "nf") normal_form = parse_enum(kNormalForms, value, "normal form");
    else if (key == "lexfreq") lex_freq = java_parse_double(value);
    else if (key == "folder") folder = text;
    else if (key == "savemodelfile") save_model_file = text;
    else if (key == "loadmodelfile") load_model_file = text;
    else if (key == "savedlexicon") saved_lexicon = text;
    else if (key == "condprob_threshold") cond_prob_threshold = java_parse_double(value);
    else if (key == "tagset") tagset = text;
    else if (key == "shortestsentence") shortest_sentence = java_parse_int(value);
    else if (key == "typeraising") type_raising = java_parse_boolean(value);
    else if (key == "trainingregimen") {
      std::vector<Action> regimen;
      for (const std::string& step : parse_list(value)) {
        regimen.push_back(parse_enum(kActions, util::java_trim(step), "training action"));
      }
      training_regimen = std::move(regimen);
    }
    else if (key == "traink") train_k = java_parse_int(value);
    else if (key == "testk") test_k = java_parse_int(value);
    else if (key == "source") source = parse_enum(kTrainings, value, "training source");
    else if (key == "threadcount") thread_count = java_parse_int(value);
    else if (key == "iobackend") io_backend = parse_enum(kIOBackends, ascii_lower(util::java_trim(value)), "backend");
    else if (key == "chartspilltodisk") chart_spill_to_disk = java_parse_boolean(value);
    else if (key == "cudabatchsentences") {
      const int parsed = java_parse_int(value);
      if (parsed < 1) throw ConfigurationError("cudaBatchSentences must be positive");
      cuda_batch_sentences = parsed;
    }
    else if (key == "ignorepunctuation") ignore_punctuation = java_parse_boolean(value);
    else if (key == "inducevalidonly") induce_valid_only = java_parse_boolean(value);
    else if (key == "longestsentence") longest_sentence = java_parse_int(value);
    else if (key == "tex_language") tex_language = ascii_lower(value);
    else if (key == "conll_dependencies") conll_dependencies = parse_enum(kCoNLLDependencies, value, "CoNLL dependency style");
    else if (key == "nounfreq") noun_freq = java_parse_double(value);
    else if (key == "verbfreq") verb_freq = java_parse_double(value);
    else if (key == "funcfreq") func_freq = java_parse_double(value);
    else if (key == "lextronly") lex_tr_only = java_parse_boolean(value);
    else if (key == "allowxbxbx") allow_xbxbx = java_parse_boolean(value);
    else if (key == "onetokenrounds") {
      const int parsed = java_parse_int(value);
      if (parsed < 1) throw ConfigurationError("oneTokenRounds must be positive");
      one_token_rounds = parsed;
    }
    else if (key == "complexargs") complex_args = java_parse_boolean(value);
    else if (key == "englishphraseseeds") english_np_seeds = english_pp_seeds = java_parse_boolean(value);
    else if (key == "englishnpseeds") english_np_seeds = java_parse_boolean(value);
    else if (key == "englishppseeds") english_pp_seeds = java_parse_boolean(value);
    else if (key == "manuallexicon") manual_lexicon = read_manual_lexicon(std::string(util::java_trim(value)));
    else if (key == "complextop") complex_top = java_parse_boolean(value);
    else if (key == "longesttestsentence") longest_test_sentence = java_parse_int(value);
    else if (key == "tagtype") tag_type = parse_enum(kTagTypes, value, "tag type");
    else if (key == "hasuniversaltags") has_universal_tags = java_parse_boolean(value);
    // The Java switch compares the lower-cased name with "printModelsVerbose",
    // so there this setting can never be given; here it works.
    else if (key == "printmodelsverbose") print_models_verbose = java_parse_boolean(value);
    else if (key == "uniformprior") uniform_prior = java_parse_boolean(value);
    else if (key == "discount") discount = java_parse_double(value);
    else if (key == "alpha_scheme") alpha_scheme = java_parse_boolean(value);
    else if (key == "alphapower") {
      std::string_view list = value;
      if (!list.empty() && list.front() == '[') {
        list = list.size() >= 2 ? list.substr(1, list.size() - 2) : std::string_view{};
      }
      std::vector<double> powers;
      for (const std::string& item : util::java_split(util::java_trim(list), ",")) {
        powers.push_back(java_parse_double(item));
      }
      alpha_power = std::move(powers);
    }
    else if (key == "maxarity") max_arity = java_parse_int(value);
    else if (key == "maxmodarity") max_mod_arity = java_parse_int(value);
    else if (key == "smallrule") small_rule = java_parse_double(value);
    else if (key == "numclusters") num_clusters = java_parse_int(value);
    else if (key == "hardbracketconstraints") hard_bracket_constraints = java_parse_boolean(value);
    else if (key == "hardentitynconstraints") hard_entity_n_constraints = java_parse_boolean(value);
    else if (key == "softbracketconstraints") soft_bracket_constraints = java_parse_boolean(value);
    else if (key == "softentitynconstraints") soft_entity_n_constraints = java_parse_boolean(value);
    else if (key == "softbracketweighting") soft_bracket_weighting = java_parse_double(value);
    else if (key == "auto_type") auto_type = parse_enum(kAutoTypes, value, "AUTO type");
    else if (key == "typechangingrules") type_changing_rules = text;
    else if (key == "autofiletoconvert") auto_file_to_convert = text;
    else if (key == "convertauto") convert_auto = parse_enum(kAutoConversions, value, "AUTO conversion");
    else if (!key.empty() && key.front() != '#') {
      throw ConfigurationError(std::format("Unknown variable: \"{}\"", name));
    }
  } catch (const std::invalid_argument& e) {
    throw ConfigurationError(std::format("{}: {}", name, e.what()));
  }
}

std::string Configuration::settings_text() const {
  std::string out;
  const auto line = [&out](std::string_view name, const std::string& value, std::string_view description) {
    out += std::format("{:<50}  # {:<50}\n", std::string(name) + '=' + value, description);
  };
  const auto section = [&line](std::string_view title) { line(title, "", ""); };

  std::vector<std::string> regimen;
  for (const Action action : training_regimen) {
    regimen.emplace_back(to_string(action));
  }
  std::vector<std::string> powers;
  for (const double power : alpha_power) {
    powers.push_back(show(power));
  }

  line("ignorePunctuation", show(ignore_punctuation), "Includes/Ignores punctuation from data");
  section("##### Grammar #####");
  line("TAGSET", show(tagset), "POS tag file location");
  line("tagType", std::string(to_string(tag_type)), "Parse with {Coarse,Fine,Universal,Induced} tags");
  line("hasUniversalTags", show(has_universal_tags), "Add column for NAACL Shared Task input/output");
  line("NF", std::string(to_string(normal_form)), "Parse with NF: {Full,Full_noPunct,Eisner,Eisner_Orig,None}");
  line("trainingRegimen", util::java_array_to_string(regimen), "Operations for experiment");
  line("typeRaising", show(type_raising), "Allow TypeRaising");
  line("lexTROnly", show(lex_tr_only), "Restrict TypeRaising to lexical items");
  line("allowXbXbX", show(allow_xbxbx), "Allow for (X/X)\\X and (X\\X)/X");
  section("##### Grammar Induction #####");
  line("uniformPrior", show(uniform_prior), "EM init w/ Uniform Trees");
  line("maxArity", show(max_arity), "Maximum lexical arity");
  line("maxModArity", show(max_mod_arity), "Maximum lexical arity for Modifiers");
  line("induceValidOnly", show(induce_valid_only), "");
  line("oneTokenRounds", show(one_token_rounds), "Local rounds per token for IOneToken");
  line("complexArgs", show(complex_args), "Allow complex arguments");
  line("englishNPSeeds", show(english_np_seeds), "Seed English NP categories");
  line("englishPPSeeds", show(english_pp_seeds), "Seed English PP categories");
  line("complexTOP", show(complex_top), "Allow TOP to complex arguments ");
  line("ALPHA_SCHEME", show(alpha_scheme), "Should hyper-parameters be used as constants or X^a schemes?");
  line("alphaPower", util::java_array_to_string(powers), "Raise variational hyperparameter to n");
  line("discount", show(discount), "PY Discount factor 0 <= d < 1");
  line("typeChangingRules", show(type_changing_rules), "Special Unary Type-Changing rules");
  section("##### Tagset Induction #####");
  line("BMMMClusters", show(bmmm_clusters), "New BMMM Tag mapping");
  section("##### Training #####");
  line("source", std::string(to_string(source)), "Training setups: induction, supervised");
  line("viterbi", show(viterbi), "");
  line("maxItr", show(max_iterations), "Max # of EM/BW Iterations");
  line("threshold", show(threshold), "EM/BW convergence threshold");
  line("# EPSILON", show(kEpsilon), "");
  section("##### Training Model #####");
  line("trainK", show(train_k), "TopK parses to be computed during training");
  line("smallRule", show(small_rule), "Minimum prob/val allowed for a rule");
  line("# largeRule", show(large_rule()), "When interpolating models, lambda cannot grow larger than 1#smallRule");
  line("NumClusters", show(num_clusters), "Number of clusters to induce with HMM");
  section("##### Training Data #####");
  line("trainFile", util::java_array_to_string(train_files), "Training file(s), comma delimited ");
  line("shortestSentence", show(shortest_sentence), "Shortest sentence to consider");
  line("longestSentence", show(longest_sentence), "Longest sentence to consider");
  section("##### Misc #####");
  line("Folder", folder, "Folder for output files");
  line("saveModelFile", save_model_file, "file to write the model");
  line("loadModelFile", load_model_file, "file to read the model");
  line("savedLexicon", saved_lexicon, "Lexicon to load");
  line("CondProb_threshold", show(cond_prob_threshold), "Threshold for discarding categories based on cond prob");
  line("threadCount", show(thread_count), "Number of threads to use");
  line("ioBackend", std::string(to_string(io_backend)), "Inside-Outside backend: cpu or cuda");
  line("chartSpillToDisk", show(chart_spill_to_disk), "Force disk storage for training charts (otherwise automatic)");
  line("cudaBatchSentences", show(cuda_batch_sentences), "Maximum sentences per serialized CUDA batch");
  line("api_key", show(api_key), "API Key for push notification from notifymyandroid.com");
  section("##### Induction's Lexical Learning #####");
  line("lexFreq", show(lex_freq), "# or percentage of words to learn");
  line("nounFreq", show(noun_freq), "# or percentage of nouns to learn");
  line("verbFreq", show(verb_freq), "# or percentage of verbs to learn");
  line("funcFreq", show(func_freq), "# or percentage of function words to learn");
  section("##### Testing #####");
  line("testFile", util::java_array_to_string(test_files), "List of test files ( comma delimited )");
  line("TEX_LANGUAGE", tex_language, "Are the sentences in chinese or other?");
  line("CONLL_DEPENDENCIES", std::string(to_string(conll_dependencies)),
       "Whether CoNLL style viterbi parses should be printed and how conjunction should be treated");
  line("longestTestSentence", show(longest_test_sentence), "Longest allowable test sentence (else: right branch)");
  line("testK", show(test_k), "Number of parses to produces at test time");
  line("AUTO_TYPE", std::string(to_string(auto_type)), "CCGBANK vs CANDC auto files");
  section("##### AUTO Conversion #####");
  line("AUTOFileToConvert", show(auto_file_to_convert), "Input file [1 auto per line] to convert");
  line("ConvertAUTO", std::string(to_string(convert_auto)), "Format to convert AUTOs to");
  section("##### Knowledge Graph #####");
  line("hardBracketConstraints", show(hard_bracket_constraints), "Use Hard Entity constraints when parsing");
  line("hardEntityNConstraints", show(hard_entity_n_constraints), "Use Hard Entity as N constraints when parsing");
  line("softBracketConstraints", show(soft_bracket_constraints), "Use Soft Entity constraints when scoring");
  line("softEntityNConstraints", show(soft_entity_n_constraints), "Use Soft Entity as N constraints when scoring");
  line("softBracketWeighting", show(soft_bracket_weighting), "1-Penalty for violating entity constraints when scoring");
  return out;
}

void Configuration::write_settings() const {
  io::TextWriter writer(std::filesystem::path(folder) / "Settings.properties");
  writer.write(settings_text());
  writer.close();
}

}  // namespace ccgi::config
