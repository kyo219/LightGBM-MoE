/*!
 * Copyright (c) 2016 Microsoft Corporation. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * Mixture-of-Experts GBDT extension for regime-switching models.
 */
#include "../mixture_gbdt.h"

#include <LightGBM/utils/log.h>
#include <LightGBM/utils/common.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace LightGBM {

std::string MixtureGBDT::SaveMixtureHeader() const {
  std::stringstream ss;
  // Full round-trip precision for the scalar header values. Tree blocks are
  // serialized at full precision by GBDT::SaveModelToString, but the default
  // stream precision here was 6 significant digits — and `lgb.train`
  // performs a save→load round-trip on EVERY trained booster (engine.py),
  // so bias / temperature / variance were silently truncated on every model,
  // drifting the loaded model's routing ~1e-6-relative from the in-memory
  // model that was validated during training.
  ss << std::setprecision(std::numeric_limits<double>::max_digits10);

  // Mixture header
  ss << "mixture\n";
  ss << "mixture_enable=1\n";
  ss << "mixture_num_experts=" << num_experts_ << "\n";
  ss << "mixture_gate_type=" << config_->mixture_gate_type << "\n";
  ss << "mixture_gate_iters_per_round=" << gate_iters_per_round_ << "\n";
  ss << "mixture_e_step_alpha=" << config_->mixture_e_step_alpha << "\n";
  ss << "mixture_e_step_loss=" << e_step_loss_type_ << "\n";
  ss << "mixture_e_step_mode=" << config_->mixture_e_step_mode << "\n";
  ss << "mixture_r_smoothing=" << config_->mixture_r_smoothing << "\n";
  ss << "mixture_smoothing_lambda=" << config_->mixture_smoothing_lambda << "\n";

  // Runtime-trained scalars used by the inference-time gate softmax. Without
  // these, a saved model loaded fresh would default to bias=0, T=1, var=1 and
  // route differently from the same model in-memory. See ComputeGateProbForInference.
  ss << "mixture_gate_temperature=" << gate_temperature_ << "\n";
  {
    ss << "mixture_expert_bias=";
    for (int k = 0; k < num_experts_; ++k) {
      if (k > 0) ss << ",";
      ss << expert_bias_[k];
    }
    ss << "\n";
  }
  {
    ss << "mixture_expert_variance=";
    for (int k = 0; k < num_experts_; ++k) {
      if (k > 0) ss << ",";
      ss << expert_variance_[k];
    }
    ss << "\n";
  }
  ss << "\n";

  return ss.str();
}

bool MixtureGBDT::SaveModelToFile(int start_iteration, int num_iterations,
                                   int feature_importance_type, const char* filename) const {
  std::ofstream file(filename);
  if (!file.is_open()) return false;

  const int gate_start = (start_iteration > 0)
      ? start_iteration * gate_iters_per_round_ : start_iteration;
  const int gate_num = (num_iterations > 0)
      ? num_iterations * gate_iters_per_round_ : num_iterations;

  // Stream components one at a time. Building the aggregate string here
  // doubled peak memory for large models and copied every byte once more.
  file << SaveMixtureHeader();
  file << "[gate_model]\n";
  file << gate_->SaveModelToString(
      gate_start, gate_num, feature_importance_type);
  file << "\n";
  for (int k = 0; k < num_experts_; ++k) {
    file << "[expert_model_" << k << "]\n";
    GBDT* component = experts_[k].get();
    file << component->SaveModelToString(
        start_iteration, num_iterations, feature_importance_type);
    file << "\n";
  }
  return static_cast<bool>(file);
}

std::string MixtureGBDT::SaveModelToString(int start_iteration, int num_iterations,
                                            int feature_importance_type) const {

  // Gate model. The gate accumulates gate_iters_per_round_ GBDT iterations
  // per MoE iteration, so an iteration RANGE expressed in MoE units must be
  // scaled before it is applied to the gate — otherwise a truncated save
  // (e.g. Python's automatic best_iteration save after early stopping) cuts
  // the gate to 1/g of the trees matching the kept experts and silently
  // changes routing.
  const int gate_start = (start_iteration > 0)
      ? start_iteration * gate_iters_per_round_ : start_iteration;
  const int gate_num = (num_iterations > 0)
      ? num_iterations * gate_iters_per_round_ : num_iterations;

  // Assemble into a plain std::string. The old stringstream pipeline held
  // one extra full copy of the (potentially 100s-of-MB) model in the
  // stream's internal buffer and copied the aggregate once more in
  // ss.str(); appending component strings scoped one at a time keeps the
  // peak at ~one model plus a single component.
  std::string result = SaveMixtureHeader();
  result += "[gate_model]\n";
  {
    std::string gate_str =
        gate_->SaveModelToString(gate_start, gate_num, feature_importance_type);
    result += gate_str;
  }
  result += "\n";

  // Expert models
  for (int k = 0; k < num_experts_; ++k) {
    result += "[expert_model_";
    result += std::to_string(k);
    result += "]\n";
    {
      GBDT* component = experts_[k].get();
      std::string expert_str = component->SaveModelToString(
          start_iteration, num_iterations, feature_importance_type);
      result += expert_str;
    }
    result += "\n";
  }

  return result;
}

bool MixtureGBDT::LoadModelFromString(const char* buffer, size_t len) {
  // Parse (buffer, len) in place. The model string can be hundreds of MB
  // (gate + K experts), and this loader runs on every lgb.train post-train
  // round-trip — the old implementation transiently held ~4 full copies
  // (std::string of the buffer, istringstream's internal copy, a substr of
  // the remainder, and one substr per component section). Only the small
  // header lines are materialized as std::string below; component sections
  // are handed to the sub-loaders as (pointer, length) slices.
  const char* const buf_end = buffer + len;
  const char* cursor = buffer;
  auto next_line = [&cursor, buf_end](std::string* out) -> bool {
    if (cursor >= buf_end) return false;
    const char* nl = static_cast<const char*>(
        memchr(cursor, '\n', static_cast<size_t>(buf_end - cursor)));
    const char* line_end = (nl == nullptr) ? buf_end : nl;
    out->assign(cursor, static_cast<size_t>(line_end - cursor));
    cursor = (nl == nullptr) ? buf_end : nl + 1;
    return true;
  };
  std::string line;

  // Read header (trim to handle Windows CRLF line endings)
  if (!next_line(&line) || Common::Trim(line) != "mixture") {
    Log::Fatal("Invalid mixture model format: expected 'mixture' header");
    return false;
  }

  // Parse mixture parameters
  std::unordered_map<std::string, std::string> params;
  while (next_line(&line)) {
    line = Common::Trim(line);
    if (line.empty() || line[0] == '[') {
      break;
    }
    size_t eq_pos = line.find('=');
    if (eq_pos != std::string::npos) {
      std::string key = Common::Trim(line.substr(0, eq_pos));
      std::string value = Common::Trim(line.substr(eq_pos + 1));
      params[key] = value;
    }
  }

  // Extract parameters. Header numerics come from an untrusted file, so
  // parse defensively: a corrupted / hand-edited header should fail with a
  // clean Fatal, not throw std::invalid_argument out of the loader or (worse)
  // accept num_experts=0 and hit UB in Softmax at predict time.
  if (params.count("mixture_num_experts")) {
    int parsed_k = 0;
    if (!Common::AtoiAndCheck(params["mixture_num_experts"].c_str(), &parsed_k)) {
      Log::Fatal("Invalid mixture model header: mixture_num_experts='%s' is not an integer",
                 params["mixture_num_experts"].c_str());
      return false;
    }
    num_experts_ = parsed_k;
  }
  if (num_experts_ < 1) {
    Log::Fatal("Invalid mixture model header: mixture_num_experts=%d (must be >= 1)",
               num_experts_);
    return false;
  }
  if (params.count("mixture_gate_iters_per_round")) {
    int parsed_g = 1;
    if (Common::AtoiAndCheck(params["mixture_gate_iters_per_round"].c_str(), &parsed_g)) {
      gate_iters_per_round_ = std::max(1, parsed_g);
    }
  } else {
    gate_iters_per_round_ = 1;  // pre-0.8.1 models did not serialize this
  }
  if (params.count("mixture_e_step_loss")) {
    e_step_loss_type_ = params["mixture_e_step_loss"];
  }

  // Restore runtime-trained gate scalars. Defaults match constructor / Init
  // values so models saved before this field was added still load correctly.
  expert_bias_.assign(num_experts_, 0.0);
  expert_variance_.assign(num_experts_, 1.0);
  gate_temperature_ = 1.0;
  if (params.count("mixture_gate_temperature")) {
    try {
      gate_temperature_ = std::stod(params["mixture_gate_temperature"]);
    } catch (...) { /* keep default */ }
  }
  auto parse_csv_doubles = [&](const std::string& csv,
                               std::vector<double>* out, int expected) {
    std::stringstream sss(csv);
    std::string tok;
    int idx = 0;
    while (std::getline(sss, tok, ',') && idx < expected) {
      try {
        (*out)[idx] = std::stod(Common::Trim(tok));
      } catch (...) {
        (*out)[idx] = 0.0;
      }
      ++idx;
    }
  };
  if (params.count("mixture_expert_bias")) {
    parse_csv_doubles(params["mixture_expert_bias"], &expert_bias_, num_experts_);
  }
  if (params.count("mixture_expert_variance")) {
    parse_csv_doubles(params["mixture_expert_variance"], &expert_variance_,
                      num_experts_);
  }

  // Store loaded parameters for GetLoadedParam (must be valid JSON).
  // We classify a value as numeric only if it parses end-to-end as a number;
  // otherwise (e.g. comma-separated lists like `mixture_expert_bias`,
  // mode strings, anything with non-digit body) we quote it.
  auto is_full_number = [](const std::string& s) {
    if (s.empty()) return false;
    char* end = nullptr;
    std::strtod(s.c_str(), &end);
    return end != nullptr && *end == '\0';
  };
  std::stringstream param_ss;
  param_ss << "{";
  bool first = true;
  for (const auto& kv : params) {
    if (!first) {
      param_ss << ", ";
    }
    first = false;
    param_ss << "\"" << kv.first << "\": ";
    if (is_full_number(kv.second)) {
      param_ss << kv.second;
    } else {
      param_ss << "\"" << kv.second << "\"";
    }
  }
  param_ss << "}";
  loaded_parameter_ = param_ss.str();

  // Find sections directly in the input buffer. Successive markers are
  // searched from the previous section's start (they appear in order in
  // anything SaveModelToString produced), so the buffer is scanned once.
  auto find_marker = [buf_end](const char* from,
                               const char* needle) -> const char* {
    const size_t n = std::strlen(needle);
    const char* found = std::search(from, buf_end, needle, needle + n);
    return (found == buf_end) ? nullptr : found;
  };
  auto skip_marker_line = [buf_end](const char* pos, size_t marker_len) {
    pos += marker_len;
    // Skip newline (handles both CRLF and LF)
    if (pos < buf_end && *pos == '\r') ++pos;
    if (pos < buf_end && *pos == '\n') ++pos;
    return pos;
  };

  const char* gate_marker = find_marker(cursor, "[gate_model]");
  if (gate_marker == nullptr) {
    Log::Fatal("Invalid mixture model format: [gate_model] section not found");
    return false;
  }
  const char* gate_begin =
      skip_marker_line(gate_marker, std::strlen("[gate_model]"));

  const char* expert0_marker = find_marker(gate_begin, "[expert_model_0]");
  if (expert0_marker == nullptr) {
    Log::Fatal("Invalid mixture model format: [expert_model_0] section not found");
    return false;
  }

  struct Section { const char* begin; size_t size; };
  Section gate_section{gate_begin,
                       static_cast<size_t>(expert0_marker - gate_begin)};

  std::vector<Section> expert_sections(num_experts_);
  const char* search_from = expert0_marker;
  for (int k = 0; k < num_experts_; ++k) {
    std::string section_name = "[expert_model_" + std::to_string(k) + "]";
    const char* marker = find_marker(search_from, section_name.c_str());
    if (marker == nullptr) {
      Log::Fatal("Invalid mixture model format: %s section not found", section_name.c_str());
      return false;
    }
    const char* begin = skip_marker_line(marker, section_name.size());
    const char* section_end = buf_end;
    if (k < num_experts_ - 1) {
      std::string next_section = "[expert_model_" + std::to_string(k + 1) + "]";
      const char* next_marker = find_marker(begin, next_section.c_str());
      if (next_marker != nullptr) {
        section_end = next_marker;
        search_from = next_marker;
      }
    }
    expert_sections[k] = {begin, static_cast<size_t>(section_end - begin)};
  }

  // GBDT::LoadModelFromString's line scanner (Common::GetLine) terminates on
  // '\n' / '\r' / '\0'. Every section SaveModelToString writes ends with a
  // newline, so an in-place slice is safe; a section that does NOT end with
  // a newline (hand-edited file) falls back to a bounded copy so the scanner
  // cannot run into the next section.
  auto load_component = [](GBDT* target, const Section& sec) -> bool {
    if (sec.size == 0 ||
        sec.begin[sec.size - 1] == '\n' || sec.begin[sec.size - 1] == '\r') {
      return target->LoadModelFromString(sec.begin, sec.size);
    }
    std::string bounded(sec.begin, sec.size);
    return target->LoadModelFromString(bounded.c_str(), bounded.size());
  };

  // Create config for loading (minimal config)
  config_ = std::unique_ptr<Config>(new Config());
  config_->mixture_num_experts = num_experts_;

  // Restore training-time mixture parameters into the freshly-default config.
  // Without this block, every save/load round-trip silently snapped these
  // back to defaults — and `lgb.train` performs that round-trip *internally*
  // at the end of training (engine.py: `booster.model_from_string(model_to_string())`),
  // so even users who never explicitly save/load were affected.
  //
  // The most user-visible symptom was Markov inference: training with
  // `mixture_r_smoothing=markov` set `use_markov_=true` during fitting, but
  // after the post-train round-trip the loaded booster had `use_markov_=false`
  // and `mixture_smoothing_lambda=0`. `predict_markov()` then silently no-ops
  // (line 3341 / 3376 guards on `use_markov_`), and Python's
  // `predict_regime_proba_markov` no-ops too because it reads `lambda=0` /
  // `smoothing="none"` out of the loaded params dict. Test-set predictions
  // diverged from validation behaviour without any error or warning.
  if (params.count("mixture_r_smoothing")) {
    config_->mixture_r_smoothing = params["mixture_r_smoothing"];
  }
  if (params.count("mixture_smoothing_lambda")) {
    try {
      config_->mixture_smoothing_lambda =
          std::stod(params["mixture_smoothing_lambda"]);
    } catch (...) { /* keep default */ }
  }
  if (params.count("mixture_e_step_alpha")) {
    try {
      config_->mixture_e_step_alpha =
          std::stod(params["mixture_e_step_alpha"]);
    } catch (...) { /* keep default */ }
  }
  if (params.count("mixture_e_step_mode")) {
    config_->mixture_e_step_mode = params["mixture_e_step_mode"];
  }
  // Re-derive smoothing-mode flags from the restored config (mirrors Init()
  // line ~266). These flags are not serialized themselves; they are computed.
  use_markov_ = (config_->mixture_r_smoothing == "markov");
  use_momentum_ = (config_->mixture_r_smoothing == "momentum");

  // Initialize experts
  experts_.clear();
  experts_.reserve(num_experts_);
  for (int k = 0; k < num_experts_; ++k) {
    experts_.emplace_back(new GBDT());
    if (!load_component(experts_[k].get(), expert_sections[k])) {
      Log::Fatal("Failed to load expert model %d", k);
      return false;
    }
  }

  // Initialize gate
  gate_.reset(new GBDT());
  if (!load_component(gate_.get(), gate_section)) {
    Log::Fatal("Failed to load gate model");
    return false;
  }

  config_->mixture_gate_type = params.count("mixture_gate_type")
      ? params["mixture_gate_type"]
      : (gate_->NumberOfTotalModel() == 0 ? "none" : "gbdt");

  // Set feature info from first expert
  if (!experts_.empty()) {
    max_feature_idx_ = experts_[0]->MaxFeatureIdx();
    feature_names_ = experts_[0]->FeatureNames();
    label_idx_ = experts_[0]->LabelIdx();
    // Set iteration count from first expert
    iter_ = experts_[0]->GetCurrentIteration();
  }

  Log::Info("MixtureGBDT: Loaded model with %d experts, %d iterations", num_experts_, iter_);
  return true;
}

}  // namespace LightGBM
