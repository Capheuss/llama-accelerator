// #119: task_result_state::update_chat_msg's plain-content fast path (common_chat_session::feed_content) must give the
// same message and the same diffs as parsing the whole output (feed), for every chunk, and the same final message.
#include "chat.h"
#include "server-task.h"

#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

// gen-L2nm-QAT-Q4_0's chat template (Tractorman/accel-gen-9M-GGUF), plain concatenation
static const char * k_template =
    "{%- for message in messages -%}\n"
    "{%- if message['role'] == 'system' -%}{{ message['content'] }}{{ '\\n\\n' }}\n"
    "{%- elif message['role'] == 'user' -%}{{ message['content'] }}{{ '\\n' }}\n"
    "{%- else -%}{{ message['content'] }}{%- if not loop.last -%}{{ '\\n' }}{%- endif -%}\n"
    "{%- endif -%}\n"
    "{%- endfor -%}\n";

static common_chat_session make_session(const std::string & json_schema) {
    auto tmpls = common_chat_templates_init(nullptr, k_template);
    common_chat_templates_inputs in;
    common_chat_msg user;
    user.role    = "user";
    user.content = "Write about rivers.";
    in.messages.push_back(user);
    in.json_schema = json_schema;
    return common_chat_session(tmpls.get(), nullptr, in);
}

static bool same_diffs(const std::vector<common_chat_msg_diff> & a, const std::vector<common_chat_msg_diff> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); i++) {
        if (!(a[i] == b[i]) || a[i].reasoning_content_delta != b[i].reasoning_content_delta) {
            return false;
        }
    }
    return true;
}

static std::string random_chunk(std::mt19937 & rng) {
    static const std::vector<std::string> pieces = {
        "a", " the", "\n", " ", "", "rivers", ",", "é", "日本", "\xF0\x9F\x8C\x8A", "  ", "\t", "<think>", "```json",
        "{\"name\":", "</s>", "\xFF",            // invalid byte
        "\xC3",                                  // truncated two-byte sequence
        "\x80",                                  // lone continuation byte
        "\xED\xA0\x80",                          // surrogate
    };
    std::string s;
    const int n = (int) (rng() % 4);
    for (int i = 0; i < n; i++) {
        s += pieces[rng() % pieces.size()];
    }
    return s;
}

// one generation: fast (update_chat_msg) against the reference (feed + compute_diffs), chunk by chunk
static void check_run(const common_chat_session & base, std::mt19937 & rng, bool filter, bool allow_invalid, int & fast_calls) {
    task_result_state  fast(base);
    common_chat_session ref = base;
    common_chat_msg     ref_prev = ref.msg();
    const int n = 1 + (int) (rng() % 40);
    for (int i = 0; i < n; i++) {
        std::string text = random_chunk(rng);
        if (!allow_invalid) {
            // valid UTF-8 only: drop the invalid pieces
            for (const char * bad : { "\xFF", "\xC3", "\x80", "\xED\xA0\x80" }) {
                for (size_t p; (p = text.find(bad)) != std::string::npos;) {
                    text.erase(p, std::string(bad).size());
                }
            }
        }
        const common_chat_input chunk(text);
        const bool was_fast = fast.chat_session.content_only();
        std::vector<common_chat_msg_diff> d_fast;
        const common_chat_msg m_fast = fast.update_chat_msg(chunk, true, d_fast, filter);
        fast_calls += was_fast && fast.chat_session.content_only();

        const common_chat_msg & m_ref = ref.feed(chunk);
        std::vector<common_chat_msg_diff> d_ref;
        if (!m_ref.empty()) {
            d_ref = common_chat_msg_diff::compute_diffs(ref_prev, m_ref);
            ref_prev = m_ref;
        }
        assert(m_fast.content == m_ref.content);
        assert(m_fast.reasoning_content == m_ref.reasoning_content);
        assert(m_fast.tool_calls.size() == m_ref.tool_calls.size());
        assert(same_diffs(d_fast, d_ref));
    }
    std::vector<common_chat_msg_diff> d_fast;
    const common_chat_msg m_fast = fast.update_chat_msg(common_chat_input(), false, d_fast, filter);
    const common_chat_msg m_ref  = ref.finish();
    assert(m_fast.content == m_ref.content);
}

int main() {
    const common_chat_session plain;                    // no template: the empty parser
    const common_chat_session tmpl   = make_session(""); // gen-L2nm's template, no tools
    const common_chat_session schema = make_session("{\"type\": \"object\"}");
    assert(plain.content_only());
    assert(tmpl.content_only());
    assert(!schema.content_only());
    printf("content_only: no template %d, gen-L2nm template %d, with a response format %d\n", plain.content_only(),
           tmpl.content_only(), schema.content_only());

    std::mt19937 rng(119);
    int runs = 0, fast_calls = 0;
    for (const common_chat_session * s : { &plain, &tmpl }) {
        for (int r = 0; r < 300; r++) {
            check_run(*s, rng, (r & 1) != 0, (r % 3) == 0, fast_calls);
            runs++;
        }
    }
    printf("%d generations, %d chunks through the fast path: messages and diffs identical to parsing\n", runs, fast_calls);
    assert(fast_calls > 0);
    return 0;
}
