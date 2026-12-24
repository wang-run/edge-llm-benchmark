// my_llm.cpp：在 RK3588 上用 RKLLM C API 跑大模型推理，并测量首字延迟、decode 速度和 KV 缓存占用。
// 接口按 RKLLM v1.3.1 的 rkllm.h 编写。用法见 usage() 和 README.md。

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "rkllm.h"

using Clock = std::chrono::steady_clock;

static double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// ================================================================ 命令行参数
struct Options {
    std::string model, prompt, prompt_file, csv, template_mode = "default";
    int rounds = 1, max_new = 64, ctx = 4096, think = 0, cb_sleep_ms = 0, abort_ms = 0;
    bool quiet = false, async = false;
    bool ignore_eos = false;         // 忽略结束标记，一直生成到 max_new
    bool keep = false;               // 由运行库保留历史对话，下一轮只发新问题
    bool no_clear = false;           // 每轮结束后不清 KV 缓存
    bool resend = false;             // 每轮把整段历史对话重新发一遍
    bool warmup = false;             // 正式计时前先空跑一轮
    std::vector<std::string> chat;   // 多轮对话的问题，一行一个
};

static void usage(const char* prog) {
    fprintf(stderr,
            "用法: %s 模型.rkllm [选项]\n"
            "  -p 提示词          直接给提示词\n"
            "  -f 文件            从文件读提示词（会去掉换行）\n"
            "  --chat 文件        多轮对话，文件里一行一个问题\n"
            "                     三个都不给：进入对话模式，输入 exit 退出\n"
            "  -n 轮数            同一个提示词跑几轮，默认 1\n"
            "  --max-new N        最多生成几个 token，默认 64\n"
            "  --ctx N            上下文长度上限，默认 4096\n"
            "  --think 0|1        Qwen3 思考模式，默认 0\n"
            "  --template 模式    default 运行库自带 | manual 手写的 Qwen3 模板 | none 不套模板 | wrong 故意套错\n"
            "  --keep             运行库保留历史，每轮只发新问题\n"
            "  --resend           每轮重发整段历史，和 --chat 一起用\n"
            "  --no-clear         每轮结束后不清 KV 缓存\n"
            "  --warmup           先空跑一轮，不计入结果\n"
            "  --ignore-eos       忽略结束标记，生成满 max-new 个\n"
            "  --cb-sleep 毫秒    在每个 token 的回调里睡这么久，观察回调对推理的影响\n"
            "  --csv 文件         把每个 token 回调的时刻写进 CSV\n"
            "  -q                 不打印回答\n"
            "  --async            用异步接口\n"
            "  --abort-ms N       异步模式下，开始 N 毫秒后中断\n",
            prog);
}

static bool parse_args(int argc, char** argv, Options& o) {
    if (argc < 2) return false;
    o.model = argv[1];
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                fprintf(stderr, "%s 后面缺值\n", name);
                exit(1);
            }
            return argv[++i];
        };
        if (a == "-p") o.prompt = next("-p");
        else if (a == "-f") o.prompt_file = next("-f");
        else if (a == "-n") o.rounds = atoi(next("-n"));
        else if (a == "--max-new") o.max_new = atoi(next("--max-new"));
        else if (a == "--ctx") o.ctx = atoi(next("--ctx"));
        else if (a == "--think") o.think = atoi(next("--think"));
        else if (a == "--template") o.template_mode = next("--template");
        else if (a == "--cb-sleep") o.cb_sleep_ms = atoi(next("--cb-sleep"));
        else if (a == "--csv") o.csv = next("--csv");
        else if (a == "-q") o.quiet = true;
        else if (a == "--async") o.async = true;
        else if (a == "--abort-ms") o.abort_ms = atoi(next("--abort-ms"));
        else if (a == "--ignore-eos") o.ignore_eos = true;
        else if (a == "--keep") o.keep = true;
        else if (a == "--no-clear") o.no_clear = true;
        else if (a == "--resend") o.resend = true;
        else if (a == "--warmup") o.warmup = true;
        else if (a == "--chat") {
            const char* path = next("--chat");
            std::ifstream in(path);
            if (!in) {
                fprintf(stderr, "打不开 --chat 文件 %s\n", path);
                exit(1);
            }
            for (std::string ln; std::getline(in, ln);) {
                if (!ln.empty() && ln.back() == '\r') ln.pop_back();   // Windows 换行
                if (!ln.empty()) o.chat.push_back(ln);
            }
        } else {
            fprintf(stderr, "不认识的参数: %s\n", a.c_str());
            return false;
        }
    }

    if (!o.prompt_file.empty()) {
        std::ifstream in(o.prompt_file);
        if (!in) {
            fprintf(stderr, "打不开提示词文件 %s\n", o.prompt_file.c_str());
            exit(1);
        }
        std::stringstream ss;
        ss << in.rdbuf();
        o.prompt = ss.str();
        o.prompt.erase(std::remove(o.prompt.begin(), o.prompt.end(), '\n'), o.prompt.end());
        o.prompt.erase(std::remove(o.prompt.begin(), o.prompt.end(), '\r'), o.prompt.end());
    }

    if (!o.chat.empty()) o.rounds = (int)o.chat.size();   // 有几个问题就跑几轮
    if (o.resend && o.chat.empty()) {
        fprintf(stderr, "--resend 要和 --chat 一起用\n");
        exit(1);
    }
    if (o.resend) o.template_mode = "none";   // 历史对话由程序自己套模板，不能让运行库再套一层
    if (o.rounds < 1) o.rounds = 1;
    return true;
}

// ================================================================ 一轮推理的状态
// 通过 rkllm_run 的 userdata 传进回调，不用全局变量，每轮新建一个。
struct RunCtx {
    Clock::time_point t_call;                 // 调用 rkllm_run 之前
    std::vector<Clock::time_point> t_tok;     // 每个 token 回调进来的时刻
    int n_normal = 0;                         // NORMAL 回调次数
    int n_waiting = 0;                        // WAITING 回调次数（一个汉字还没凑齐）
    size_t waiting_bytes = 0;                 // WAITING 回调带来的字节数
    std::atomic<bool> finished{false};
    std::atomic<bool> error{false};
    Clock::time_point t_finish;               // 收到 FINISH 的时刻
    RKLLMPerfStat perf{};                     // 运行库自己的性能统计
    std::string text;                         // 完整回答
    std::thread::id cb_thread;                // 回调所在线程
    int cb_sleep_ms = 0;
    bool quiet = false;
};

// ================================================================ 回调
// 运行库每生成一个 token 调一次，结束或出错时再调一次。返回 0 表示继续。
// 同步模式下，回调和 rkllm_run 在同一个线程里执行，回调里耗时会直接拖慢生成。
int result_callback(RKLLMResult* result, void* userdata, LLMCallState state) {
    auto now = Clock::now();   // 最先取时间，后面的处理不计入
    RunCtx* ctx = static_cast<RunCtx*>(userdata);
    ctx->cb_thread = std::this_thread::get_id();

    if (state == RKLLM_RUN_NORMAL) {
        ctx->t_tok.push_back(now);
        ctx->n_normal += 1;
        if (result && result->text) {
            if (!ctx->quiet) {
                printf("%s", result->text);
                fflush(stdout);   // 立刻输出，否则接管道时会攒一大块
            }
            ctx->text += result->text;
        }
        if (ctx->cb_sleep_ms > 0) usleep(ctx->cb_sleep_ms * 1000);
    } else if (state == RKLLM_RUN_WAITING) {
        ctx->t_tok.push_back(now);   // 也生成了一个 token，只是还拼不成一个完整的字
        ctx->n_waiting += 1;
        if (result && result->text) ctx->waiting_bytes += strlen(result->text);
        if (ctx->cb_sleep_ms > 0) usleep(ctx->cb_sleep_ms * 1000);
    } else if (state == RKLLM_RUN_FINISH) {
        ctx->t_finish = now;
        if (result) ctx->perf = result->perf;   // 性能统计只在 FINISH 时有
        if (!ctx->quiet) printf("\n");
        ctx->finished = true;   // 最后才置位：异步模式下主线程看到它就会去读上面的数据
    } else if (state == RKLLM_RUN_ERROR) {
        ctx->error = true;
        fprintf(stderr, "运行库报错\n");
    }
    return 0;
}

// ================================================================ 统计
static void report(int round, const RunCtx& c, Clock::time_point t_ret, std::thread::id main_thread) {
    const int n = (int)c.t_tok.size();

    // 首字延迟：从调用 rkllm_run 之前，到第一个 token 回调进来。
    double ttft = (n > 0) ? ms_between(c.t_call, c.t_tok.front()) : -1;
    // decode 速度：第一个 token 由 prefill 产生，所以是 n-1 个 token 除以首尾两个回调的间隔。
    double self_tps = (n > 1) ? ((n - 1) / (ms_between(c.t_tok.front(), c.t_tok.back()) / 1000.0)) : 0;

    double first_to_finish = (n > 0 && c.finished) ? ms_between(c.t_tok.front(), c.t_finish) : -1;
    double finish_to_ret = c.finished ? ms_between(c.t_finish, t_ret) : -1;
    double total = ms_between(c.t_call, t_ret);
    const RKLLMPerfStat& p = c.perf;
    double rt_gen_tps = p.generate_time_ms > 0 ? p.generate_tokens / (p.generate_time_ms / 1000.0) : 0;

    // rt_ 开头的是运行库报的，其余是自己量的，两组可以互相核对。
    printf("ROUND r=%d ttft_ms=%.2f rt_prefill_ms=%.2f rt_prefill_tok=%d cb_tokens=%d normal=%d waiting=%d "
           "waiting_bytes=%zu self_decode_tps=%.3f rt_gen_ms=%.2f rt_gen_tok=%d rt_gen_tps=%.3f "
           "first_to_finish_ms=%.2f finish_to_return_ms=%.3f total_ms=%.2f rt_mem_mb=%.2f same_thread=%d finished=%d\n",
           round, ttft, p.prefill_time_ms, p.prefill_tokens, n, c.n_normal, c.n_waiting, c.waiting_bytes, self_tps,
           p.generate_time_ms, p.generate_tokens, rt_gen_tps, first_to_finish, finish_to_ret, total,
           p.memory_usage_mb, c.cb_thread == main_thread ? 1 : 0, c.finished ? 1 : 0);
    fflush(stdout);
}

// 每个 token 回调的时刻（相对 t_call 的毫秒数）写进 CSV
static void append_csv(const std::string& path, int round, const RunCtx& c) {
    if (path.empty()) return;
    bool fresh = access(path.c_str(), F_OK) != 0;
    FILE* f = fopen(path.c_str(), "a");
    if (!f) return;
    if (fresh) fprintf(f, "round,idx,ms_since_call\n");
    for (size_t i = 0; i < c.t_tok.size(); i++) fprintf(f, "%d,%zu,%.3f\n", round, i, ms_between(c.t_call, c.t_tok[i]));
    fclose(f);
}

// ================================================================ 对话模板和 KV 缓存
// Qwen3 关思考模式的模板。后缀里那段空的 <think> 告诉模型：思考已经结束，直接回答。
static const char* const QWEN3_PREFIX = "<|im_start|>user\n";
static const char* const QWEN3_POSTFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

static std::string wrap_user(const std::string& q) { return QWEN3_PREFIX + q + QWEN3_POSTFIX; }

// KV 缓存里现在有几个位置。每个 batch 一个数，这里 n_batch = 1，只看第 0 个。
static int kv_size(LLMHandle h) {
    int sizes[8] = {0};
    return rkllm_get_kv_cache_size(h, sizes) == 0 ? sizes[0] : -1;
}

// ================================================================ 主流程
int main(int argc, char** argv) {
    Options opt;
    if (!parse_args(argc, argv, opt)) {
        usage(argv[0]);
        return 1;
    }
    if (!opt.csv.empty()) remove(opt.csv.c_str());

    // ---- 1. 模型参数和初始化
    RKLLMParam param = rkllm_createDefaultParam();
    param.model_path = opt.model.c_str();
    param.max_context_len = opt.ctx;
    param.max_new_tokens = opt.max_new;
    param.top_k = 1;   // 每步只取分数最高的 token（贪心），结果可复现
    param.top_p = 0.95;
    param.temperature = 0.8;
    param.presence_penalty = 0;
    param.skip_special_token = true;
    param.ignore_eos_token = opt.ignore_eos;
    param.is_async = opt.async;
    param.extend_param.base_domain_id = 0;
    param.extend_param.embed_flash = 1;   // 词嵌入表从闪存按行查，不常驻内存

    RKLLMCallback cb{};
    cb.result_callback = result_callback;
    LLMHandle handle = nullptr;
    auto t0 = Clock::now();
    int ret = rkllm_init(&handle, &param, &cb);
    auto t1 = Clock::now();
    if (ret != 0) {
        fprintf(stderr, "模型初始化失败：%d\n", ret);
        return 1;
    }
    printf("INIT init_ms=%.2f\n", ms_between(t0, t1));
    // repeat_penalty、frequency_penalty 用运行库默认值，打印出来方便复现
    printf("PARAM top_k=%d repeat_penalty=%.2f frequency_penalty=%.2f presence_penalty=%.2f\n", param.top_k,
           param.repeat_penalty, param.frequency_penalty, param.presence_penalty);

    // ---- 2. 对话模板
    if (opt.template_mode == "manual") {
        ret = rkllm_set_chat_template(handle, "", QWEN3_PREFIX, QWEN3_POSTFIX);
    } else if (opt.template_mode == "none") {
        ret = rkllm_set_chat_template(handle, "", "", "");
    } else if (opt.template_mode == "wrong") {
        // DeepSeek-R1 的模板，用来观察模板不匹配的后果。全角竖线写成 UTF-8 字节
        ret = rkllm_set_chat_template(handle, "", "<\xef\xbd\x9cUser\xef\xbd\x9c>", "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>");
    }
    if (ret != 0) fprintf(stderr, "rkllm_set_chat_template 返回 %d\n", ret);
    printf("TEMPLATE mode=%s\n", opt.template_mode.c_str());

    // ---- 3. 输入和推理参数，每轮共用
    RKLLMInput input{};
    input.role = "user";
    input.enable_thinking = (opt.think != 0);
    input.input_type = RKLLM_INPUT_PROMPT;

    RKLLMInferParam infer{};
    infer.mode = RKLLM_INFER_GENERATE;
    infer.keep_history = opt.keep ? 1 : 0;
    infer.max_new_tokens = opt.max_new;

    // ---- 4. 预热：进程里第一次推理明显偏慢，先空跑一轮再清掉缓存
    if (opt.warmup && (!opt.prompt.empty() || !opt.chat.empty())) {
        std::string w = opt.chat.empty() ? opt.prompt : (opt.resend ? wrap_user(opt.chat[0]) : opt.chat[0]);
        RunCtx wctx;
        wctx.quiet = true;
        input.prompt_input = w.c_str();
        rkllm_run(handle, &input, &infer, &wctx);
        rkllm_clear_kv_cache(handle, 1, nullptr, nullptr);
        printf("WARMUP done kv_after_clear=%d\n", kv_size(handle));
        fflush(stdout);
    }

    // ---- 5. 逐轮推理
    std::string history;   // --resend 时，前面几轮对话拼成的文字
    const std::thread::id main_thread = std::this_thread::get_id();
    const bool interactive = opt.prompt.empty() && opt.chat.empty();
    int round = 0;
    bool failed = false;
    while (true) {
        std::string prompt = opt.prompt;
        std::string question;
        if (interactive) {
            printf("\nuser: ");
            fflush(stdout);
            if (!std::getline(std::cin, prompt) || prompt == "exit") break;
            if (prompt.empty()) continue;
        } else if (round >= opt.rounds) {
            break;
        }
        if (!opt.chat.empty()) {
            question = opt.chat[round];
            prompt = opt.resend ? history + wrap_user(question) : question;
        }
        round++;
        input.prompt_input = prompt.c_str();

        RunCtx ctx;
        ctx.cb_sleep_ms = opt.cb_sleep_ms;
        ctx.quiet = opt.quiet;
        if (!opt.quiet) printf("robot: ");
        fflush(stdout);

        Clock::time_point t_ret{};
        if (!opt.async) {
            // 计时点紧贴调用，不把打印和准备输入的时间算进首字延迟
            ctx.t_call = Clock::now();
            ret = rkllm_run(handle, &input, &infer, &ctx);   // 这一轮全部生成完才返回
            t_ret = Clock::now();
        } else {
            ctx.t_call = Clock::now();
            ret = rkllm_run_async(handle, &input, &infer, &ctx);   // 马上返回，回调在别的线程里来
            printf("ASYNC run_async_return_ms=%.3f\n", ms_between(ctx.t_call, Clock::now()));
            bool aborted = false;
            while (ret == 0 && !ctx.finished && !ctx.error) {   // 启动失败就不会有回调，不能等
                if (opt.abort_ms > 0 && !aborted && ms_between(ctx.t_call, Clock::now()) > opt.abort_ms) {
                    int ar = rkllm_abort(handle);
                    aborted = true;
                    printf("\nASYNC abort_ret=%d at_ms=%.1f\n", ar, ms_between(ctx.t_call, Clock::now()));
                }
                if (aborted && rkllm_is_running(handle) != 1) break;   // 中断后可能等不到 FINISH
                usleep(1000);
            }
            t_ret = Clock::now();
        }
        if (ret != 0 || ctx.error) {
            fprintf(stderr, "第 %d 轮推理失败，返回 %d\n", round, ret);
            failed = true;
            break;
        }

        report(round, ctx, t_ret, main_thread);
        append_csv(opt.csv, round, ctx);

        // 回答里没有结束标记（skip_special_token 把它去掉了），拼历史时要自己补上
        if (opt.resend) history += wrap_user(question) + ctx.text + "<|im_end|>\n";

        // 默认每轮清缓存，各轮互不影响。第 2 个参数 1 表示保留系统提示词
        int kv_after_run = kv_size(handle), kv_after_clear = -1;
        if (!opt.keep && !opt.no_clear) {
            rkllm_clear_kv_cache(handle, 1, nullptr, nullptr);
            kv_after_clear = kv_size(handle);
        }
        printf("KV r=%d after_run=%d after_clear=%d\n", round, kv_after_run, kv_after_clear);
        fflush(stdout);
    }

    // ---- 6. 释放
    rkllm_destroy(handle);
    return failed ? 1 : 0;
}
