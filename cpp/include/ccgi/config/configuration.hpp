#pragma once

#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ccgi::config {

/// Steps of a training regimen (CCGInduction.experiments.Action).
enum class Action {
  MergeTrainTest, I, IOneToken, ITr, InduceTags, LoadLexicon, BW, readTrainingFiles,
  B0, B1, B1Mod, B1ModTR, B2, B2Mod, B2ModTR, B3Mod_B2TR_B0Else,
  Supervised, SupervisedTest, IO, Test, PrintModel, lexicalize, GrowTrainingSet,
  PruneLexicon, RemapTags, TrimDistributions,
  PCFGModel, AAAI12Model, ArgumentModel, HDPArgumentModel, HDPArgumentModelBabySRLSupervised,
  Save, Viterbi, LoadWeightedLexicon, Load, readTypeChanging,
};

enum class Training { induction, supervised, tagInduction };
enum class NormalForm { Full, Full_noPunct, Eisner, Eisner_Orig, None };
enum class TagType { Coarse, Fine, Universal, Induced, Custom };
enum class AutoType { CCGBANK, CANDC };
enum class CoNLLDependency { None, CC_X1___CC_X2, X1_CC___X1_X2, X1_CC___CC_X2, X1_X2___X2_CC, X2_X1___X2_CC };
enum class AutoConversion { PARG, CONLL, TEX };
/// Where inside-outside runs. cpu and cuda score the forests of many
/// sentences as flat arrays, on the threads of the program or on a GPU.
/// Not in the Java version: reference, the kernels of the GPU as loops on
/// one thread, and recursive, the walk over the charts that is Java's cpu
/// (cpu falls back on it where the batches cannot be used).
enum class IOBackend { cpu, cuda, reference, recursive };

std::string_view to_string(Action value);
std::string_view to_string(Training value);
std::string_view to_string(NormalForm value);
std::string_view to_string(TagType value);
std::string_view to_string(AutoType value);
std::string_view to_string(CoNLLDependency value);
std::string_view to_string(AutoConversion value);
std::string_view to_string(IOBackend value);

/// Thrown for unreadable files, unknown settings and malformed values.
class ConfigurationError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

/// Experiment settings (CCGInduction.Configuration). The reference keeps them
/// in static fields; here they are an ordinary value that is passed around.
/// Defaults equal the Java defaults.
struct Configuration {
  // ---- Data
  bool ignore_punctuation = false;
  std::optional<std::string> tagset;  // TAGSET: POS tag mapping file
  TagType tag_type = TagType::Fine;
  bool has_universal_tags = true;

  // ---- Grammar
  NormalForm normal_form = NormalForm::Full;
  bool type_raising = true;
  bool lex_tr_only = false;
  bool allow_xbxbx = false;

  // ---- Grammar induction
  bool uniform_prior = false;
  int max_arity = 3;
  int max_mod_arity = 2;
  bool induce_valid_only = true;
  bool complex_args = false;
  int one_token_rounds = 3;
  bool english_np_seeds = false;  // NP for PRP/NNP/NNPS, NP/N for DT
  bool english_pp_seeds = false;  // PP for IN, and PP/NP (PP/N without the NP seeds)
  /// Words whose categories are given (manualLexicon, a JSON object of
  /// word -> categories): keys in lower case. Such a word is parsed with
  /// these categories only and nothing is induced for its tokens.
  std::map<std::string, std::vector<std::string>> manual_lexicon;
  bool complex_top = false;
  std::vector<double> alpha_power{0.0, 0.0, 0.0};
  bool alpha_scheme = false;
  double discount = 0.0;  // Pitman-Yor discount, 0 <= d < 1
  std::optional<std::string> type_changing_rules;
  std::optional<std::string> bmmm_clusters;

  // ---- Training
  std::vector<Action> training_regimen{Action::I, Action::I, Action::B1ModTR, Action::Test};
  Training source = Training::induction;
  bool viterbi = false;
  int max_iterations = 2000;
  double threshold = 0.001;
  int train_k = 1;
  double small_rule = -25;
  int num_clusters = 45;
  std::vector<std::string> train_files{"data/Corpus.PTB"};
  int shortest_sentence = 1;
  int longest_sentence = 20;

  // ---- Output and runtime
  std::string folder;
  std::string save_model_file = "Model";
  std::string load_model_file = "Model";
  std::string saved_lexicon = "Lexicon.txt.gz";
  double cond_prob_threshold = 0.01;
  int thread_count = default_thread_count();
  IOBackend io_backend = IOBackend::cpu;
  bool chart_spill_to_disk = false;
  int cuda_batch_sentences = 200;
  bool print_models_verbose = true;
  std::optional<std::string> api_key;  // accepted for compatibility, unused

  // ---- Lexical learning
  double lex_freq = 5;
  double noun_freq = 0;
  double verb_freq = 0;
  double func_freq = 0;

  // ---- Testing
  std::vector<std::string> test_files{"data/CCGbank.00.PTB"};
  std::string tex_language = "other";
  CoNLLDependency conll_dependencies = CoNLLDependency::CC_X1___CC_X2;
  int longest_test_sentence = 200;
  int test_k = 1;
  AutoType auto_type = AutoType::CCGBANK;

  // ---- AUTO conversion
  std::optional<std::string> auto_file_to_convert;
  AutoConversion convert_auto = AutoConversion::TEX;

  // ---- Knowledge graph constraints
  bool hard_bracket_constraints = false;
  bool hard_entity_n_constraints = false;
  bool soft_bracket_constraints = false;
  bool soft_entity_n_constraints = false;
  double soft_bracket_weighting = 0.9;

  /// log-space count given to unseen events.
  static constexpr double kEpsilon = -20;

  // ---- Derived values
  [[nodiscard]] double log_discount() const;
  [[nodiscard]] double soft_bracket_weighting_log() const;
  [[nodiscard]] double soft_bracket_weighting_penalty_log() const;
  /// log(1 - exp(small_rule)): the largest interpolation weight.
  [[nodiscard]] double large_rule() const;

  /// Reads a properties file. '#' starts a comment and names are not case sensitive.
  static Configuration from_file(const std::filesystem::path& file);

  /// Like the Java command line: the first argument is the properties file,
  /// later "name=value" arguments override it.
  static Configuration from_arguments(std::span<const std::string> arguments);

  /// Applies one setting; throws ConfigurationError when the name is unknown
  /// or the value malformed.
  void set(std::string_view name, std::string_view value);

  /// The content of Settings.properties, as the reference writes it.
  [[nodiscard]] std::string settings_text() const;

  /// Writes settings_text() to `folder`/Settings.properties.
  void write_settings() const;

  static int default_thread_count();
};

}  // namespace ccgi::config
