#include <jni.h>
#include <llama.h>
#include <android/log.h>

#include <algorithm>
#include <string>
#include <vector>

namespace {
struct TutorSession {
    llama_model * model = nullptr;
    llama_context * context = nullptr;
    const llama_vocab * vocab = nullptr;
    std::vector<llama_token> cached;  // tokens currently held in the KV cache
};

void setBatch(llama_batch_ext * batch, const llama_token * tokens, int32_t count, llama_pos startPosition) {
    llama_batch_ext_clear(batch);
    for (int32_t index = 0; index < count; ++index) {
        const int32_t slot = llama_batch_ext_add_token(batch, 0, tokens[index]);
        const llama_pos position = startPosition + index;
        llama_batch_ext_set_pos(batch, slot, &position);
    }
    if (count > 0) llama_batch_ext_set_output_logits(batch, count - 1, true);
}

void freeSession(TutorSession * session) {
    if (session == nullptr) return;
    if (session->context != nullptr) llama_free(session->context);
    if (session->model != nullptr) llama_model_free(session->model);
    delete session;
    llama_backend_free();
}
}

extern "C" JNIEXPORT jlong JNICALL
Java_org_laoshi_app_Brain_nativeOpen(JNIEnv * env, jobject, jstring model_path) {
    const char * path = env->GetStringUTFChars(model_path, nullptr);
    llama_backend_init();
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(path, model_params);
    env->ReleaseStringUTFChars(model_path, path);
    if (model == nullptr) {
        llama_backend_free();
        return 0;
    }

    llama_context_params context_params = llama_context_default_params();
    context_params.n_ctx = 3072;
    context_params.n_batch = 512;
    context_params.n_threads = 4;
    context_params.n_threads_batch = 4;
    llama_context * context = llama_init_from_model(model, context_params);
    if (context == nullptr) {
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }
    auto * session = new TutorSession{model, context, llama_model_get_vocab(model)};
    return reinterpret_cast<jlong>(session);
}

extern "C" JNIEXPORT jstring JNICALL
Java_org_laoshi_app_Brain_nativeGenerate(
    JNIEnv * env,
    jobject,
    jlong handle,
    jstring prompt_text,
    jint max_tokens
) {
    auto * session = reinterpret_cast<TutorSession *>(handle);
    const char * prompt_chars = env->GetStringUTFChars(prompt_text, nullptr);
    const std::string prompt(prompt_chars);
    env->ReleaseStringUTFChars(prompt_text, prompt_chars);
    if (session == nullptr || prompt.empty()) return env->NewStringUTF("");

    const int32_t required = -llama_tokenize(
        session->vocab,
        prompt.c_str(),
        static_cast<int32_t>(prompt.size()),
        nullptr,
        0,
        true,
        true
    );
    if (required <= 0 || required >= 2600) return env->NewStringUTF("");
    std::vector<llama_token> prompt_tokens(static_cast<size_t>(required));
    if (llama_tokenize(
            session->vocab,
            prompt.c_str(),
            static_cast<int32_t>(prompt.size()),
            prompt_tokens.data(),
            required,
            true,
            true
        ) < 0) return env->NewStringUTF("");

    // Reuse the KV cache for the shared prefix (system prompt + earlier turns); only new tokens are processed.
    size_t keep = 0;
    while (keep < session->cached.size() && keep < prompt_tokens.size() && session->cached[keep] == prompt_tokens[keep]) ++keep;
    if (keep >= prompt_tokens.size()) keep = prompt_tokens.size() - 1;  // must decode at least one token for logits
    llama_memory_t memory = llama_get_memory(session->context);
    if (keep > 0 && keep < session->cached.size() &&
        !llama_memory_seq_rm(memory, 0, static_cast<llama_pos>(keep), -1)) {
        keep = 0;  // this model's state can't be trimmed (e.g. hybrid/recurrent layers)
    }
    if (keep == 0) llama_memory_clear(memory, true);
    session->cached.assign(prompt_tokens.begin(), prompt_tokens.begin() + static_cast<long>(keep));

    llama_batch_ext * batch = llama_batch_ext_init(session->context);
    if (batch == nullptr) return env->NewStringUTF("");
    const int32_t fresh = required - static_cast<int32_t>(keep);
    for (int32_t offset = 0; offset < fresh; offset += 512) {
        const int32_t count = std::min<int32_t>(512, fresh - offset);
        setBatch(batch, prompt_tokens.data() + keep + offset, count, static_cast<llama_pos>(keep + offset));
        if (llama_process(session->context, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            llama_batch_ext_free(batch);
            session->cached.clear();
            llama_memory_clear(memory, true);
            return env->NewStringUTF("");
        }
    }
    session->cached.assign(prompt_tokens.begin(), prompt_tokens.end());
    __android_log_print(ANDROID_LOG_INFO, "LaoshiBrain", "prompt %d tokens, reused %zu", required, keep);

    llama_sampler * sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
    std::string output;
    llama_pos position = required;
    const int limit = std::clamp(static_cast<int>(max_tokens), 1, 300);
    for (int index = 0; index < limit; ++index) {
        const llama_token token = llama_sampler_sample(sampler, session->context, -1);
        if (llama_vocab_is_eog(session->vocab, token)) break;
        char piece[256];
        int32_t length = llama_token_to_piece(session->vocab, token, piece, sizeof(piece), 0, true);
        if (length < 0) {
            std::vector<char> expanded(static_cast<size_t>(-length));
            length = llama_token_to_piece(session->vocab, token, expanded.data(), static_cast<int32_t>(expanded.size()), 0, true);
            if (length > 0) output.append(expanded.data(), static_cast<size_t>(length));
        } else if (length > 0) {
            output.append(piece, static_cast<size_t>(length));
        }
        if (output.size() > 2'000) break;
        setBatch(batch, &token, 1, position++);
        session->cached.push_back(token);
        if (llama_process(session->context, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) break;
    }
    llama_sampler_free(sampler);
    llama_batch_ext_free(batch);
    return env->NewStringUTF(output.c_str());
}

extern "C" JNIEXPORT void JNICALL
Java_org_laoshi_app_Brain_nativeClose(JNIEnv *, jobject, jlong handle) {
    freeSession(reinterpret_cast<TutorSession *>(handle));
}
