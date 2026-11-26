// #31: a streamed chat chunk that only adds text, written directly (to_sse_oaicompat_chat_text), must be the bytes
// the server writes through its JSON tree (format_oai_sse(to_json())), and every other chunk must take that path.
#include "server-common.h"
#include "server-task.h"

#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <regex>
#include <string>

// "created" is the second the chunk was written; the two are written moments apart
static std::string same_second(const std::string & s) {
    return std::regex_replace(s, std::regex("\"created\":[0-9]+"), "\"created\":0");
}

static server_task_result_cmpl_partial chunk(const std::string & text) {
    server_task_result_cmpl_partial p;
    p.res_type          = TASK_RESPONSE_TYPE_OAI_CHAT;
    p.n_decoded         = 7;
    p.index             = 0;
    p.oaicompat_cmpl_id = "chatcmpl-abc\"123";
    p.oaicompat_model   = "/models/accel-lm-5M \\ Q4_0.gguf";
    p.is_updated        = true;
    common_chat_msg_diff diff;
    diff.content_delta = text;
    p.oaicompat_msg_diffs = { diff };
    return p;
}

int main() {
    const std::string texts[] = { "The", " he said \"hi\"\n", "tab\tback\\slash", "caf\xc3\xa9 \xe2\x86\x92", "ctrl\x01\x1f",
                                  "bad utf8 \xff\xfe", "</script>", " " };
    for (const auto & text : texts) {
        auto p = chunk(text);
        std::string fast;
        assert(p.to_sse_oaicompat_chat_text(fast));
        const std::string slow = format_oai_sse(p.to_json());
        if (same_second(fast) != same_second(slow)) {
            fprintf(stderr, "differs for %s:\n  fast %s  slow %s", text.c_str(), fast.c_str(), slow.c_str());
            return 1;
        }
    }
    // every other kind of chunk takes the JSON path
    std::string out;
    auto first = chunk("x");
    first.n_decoded = 1; // carries the role
    assert(!first.to_sse_oaicompat_chat_text(out));
    auto progress = chunk("x");
    progress.is_progress = true;
    assert(!progress.to_sse_oaicompat_chat_text(out));
    auto begin = chunk("x");
    begin.is_begin = true;
    assert(!begin.to_sse_oaicompat_chat_text(out));
    auto two = chunk("x");
    two.oaicompat_msg_diffs.push_back(two.oaicompat_msg_diffs[0]);
    assert(!two.to_sse_oaicompat_chat_text(out));
    auto none = chunk("x");
    none.oaicompat_msg_diffs.clear();
    assert(!none.to_sse_oaicompat_chat_text(out));
    auto reasoning = chunk("x");
    reasoning.oaicompat_msg_diffs[0].reasoning_content_delta = "think";
    assert(!reasoning.to_sse_oaicompat_chat_text(out));
    auto tool = chunk("x");
    tool.oaicompat_msg_diffs[0].tool_call_index = 0;
    assert(!tool.to_sse_oaicompat_chat_text(out));
    auto probs = chunk("x");
    probs.prob_output.probs.push_back({ 1, "x", 0.5f });
    assert(!probs.to_sse_oaicompat_chat_text(out));
    auto other = chunk("x");
    other.res_type = TASK_RESPONSE_TYPE_OAI_CMPL;
    assert(!other.to_sse_oaicompat_chat_text(out));
    auto not_updated = chunk("x");
    not_updated.is_updated = false;
    assert(!not_updated.to_sse_oaicompat_chat_text(out));
    puts("chat text chunk: byte-identical to the JSON path (quotes, newlines, control chars, invalid UTF-8); other chunks refused PASS");
    return 0;
}
