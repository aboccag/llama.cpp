#pragma once

#include "llama.h"

#include <string>
#include <vector>

struct llama_vocab;
struct llama_grammar;

// sampler chain

struct llama_sampler_chain {
    llama_sampler_chain_params params;

    // has .backend_init() been called?
    bool is_init = false;

    uint32_t n_nodes = 0;

    struct info {
        bool is_backend;

        llama_sampler * ptr;
    };

    std::vector<info> samplers;

    // pre-allocated buffer for llama_sampler_sample to avoid repeated allocations
    std::vector<llama_token_data> cur;

    // timing

    mutable int64_t t_sample_us;

    mutable int32_t n_sample;
};

uint32_t llama_sampler_backend_n_nodes(const llama_sampler * sampler);
void llama_sampler_backend_begin(llama_sampler * sampler);

// what the graph of a backend sampler depends on: equal strings mean that the same graph works for both samplers
// it does not cover the state (the seed, the RNG), which only sets the inputs of the graph
std::string llama_sampler_backend_config(const llama_sampler * sampler);

// whether llama_sampler_i::backend_apply handles llama_sampler_data::n_rows > 1
bool llama_sampler_backend_can_batch(const llama_sampler * sampler);

// the input tensors that the sampler created for the last graph it was added to. a graph that is kept saves them after the
// build and restores them before llama_sampler_i::backend_set_input
// save returns false if a sampler has graph state that is not covered, then the graph can only be used until the next build
bool llama_sampler_backend_save_inputs   (const llama_sampler * sampler, std::vector<std::vector<ggml_tensor *>> & inputs);
void llama_sampler_backend_restore_inputs(      llama_sampler * sampler, const std::vector<std::vector<ggml_tensor *>> & inputs);

struct llama_sampler * llama_sampler_init_dry_testing(
        float   dry_multiplier,
        float   dry_base,
        int32_t dry_allowed_length,
        int32_t dry_penalty_last_n,
        const std::vector<std::vector<llama_token>> & seq_breakers);
