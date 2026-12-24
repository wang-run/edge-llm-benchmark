# edge-llm-benchmark

在 RK3588 上部署 Qwen3-1.7B，用 C++ 调用 RKLLM C API 做推理，测量首字延迟、decode 速度和 KV 缓存占用，并和 llama.cpp 的 CPU 推理对比。

## 主要结果

提示词 132 个 token，每轮之间清 KV 缓存：

| 指标 | NPU（RKLLM W8A8） | CPU（llama.cpp Q8_0，4 个 A76） |
|---|---|---|
| prefill | 276.9 tokens/s（476.75 ms） | 82.9 tokens/s（1592.6 ms） |
| 首字延迟（自测） | 483 ms | 未测 |
| decode | 13.96 tokens/s | 13.45 tokens/s |

- **prefill：NPU 快 3.3 倍。** 这一步一次算完整段输入，主要看算力。
- **decode：两边基本持平。** 每生成一个 token 都要把权重读一遍，CPU 和 NPU 共用同一条 DDR。CPU 的等效读取带宽约为理论值 33.8 GB/s 的 73%，由此推断瓶颈在内存带宽，还没有直接验证。

### 多轮对话的首字延迟

同样 6 轮对话，三种管理历史的方式：

| 轮次 | 整段重发，每轮清缓存 | 整段重发，不清缓存 | 运行库保留历史 |
|---|---|---|---|
| 1 | 128.9 ms（30 个 token） | 126.7 ms（30） | 131.4 ms（30） |
| 2 | 376.8 ms（110） | 302.7 ms（80） | 133.0 ms（26） |
| 3 | 708.7 ms（194） | 343.0 ms（84） | 161.7 ms（40） |
| 6 | 1533.7 ms（441） | 370.8 ms（69） | 146.5 ms（21） |

括号里是这一轮实际 prefill 的 token 数。

- 第 6 轮，保留历史比整段重发快约 10 倍。对话越长，差距越大。
- 整段重发但不清缓存时，RKLLM v1.3.1 只复用和**上一轮输入**相同的前缀，上一轮**生成的回答**仍要重新计算。运行库闭源，这是黑盒实验得到的结论。

### 上下文越长，decode 越慢

NPU 上，上下文从 0～256 增长到 3072～3584 个 token 时，decode 从 13.80 降到 6.48 tokens/s。每个位置的 KV 缓存占 112 KiB，4096 个位置共 448 MiB。

完整数据在 [`results/`](results/)。

## 测量方法

- 硬件：RK3588，4×Cortex-A76 + 4×Cortex-A55，三核 NPU。
- 固定频率：A76 2256 MHz、NPU 1 GHz、DDR 2112 MHz，加风扇。不固定频率时，过热降频会让结果大幅波动。
- NPU 的主要结果跑 11 轮，第 1 轮当预热，其余取中位数。CPU 用 `llama-bench`，绑定 4 个 A76，取 5 次平均。
- 首字延迟：从调用 `rkllm_run` 之前，到第一个 token 的回调进来。
- decode 速度：第一个 token 由 prefill 产生，所以用（token 数 − 1）除以首尾两个回调的间隔。
- 自测时间和运行库自己报的统计同时输出，互相核对。

已知限制：

- NPU 和 CPU 用的量化格式不同（W8A8 和 Q8_0），比较的是两套部署方案，不是纯硬件。
- CPU 跑长提示词时最高到 85 °C，2048 个 token 那一组可能受到降频影响。

## 编译

先从 Rockchip 官方的 rknn-llm 仓库下载 RKLLM SDK v1.3.1，并自行转换好 `.rkllm` 模型。本仓库不包含运行库和模型。

```bash
cmake -S . -B build -DRKLLM_API_PATH=<SDK>/rkllm-runtime/Linux/librkllm_api
cmake --build build
```

## 运行

```bash
# 单轮：132 个 token 的提示词，生成 64 个，跑 11 轮
./build/my_llm model.rkllm -f prompts/base_132tok.txt -n 11 --max-new 64 -q

# 多轮对话，三种方式
./build/my_llm model.rkllm --chat prompts/chat6.txt --max-new 128 --warmup --resend
./build/my_llm model.rkllm --chat prompts/chat6.txt --max-new 128 --warmup --resend --no-clear
./build/my_llm model.rkllm --chat prompts/chat6.txt --max-new 128 --warmup --keep
```

每轮输出一行 `ROUND`（时间和 token 数）和一行 `KV`（缓存占用）。直接运行 `./build/my_llm` 可以看到全部选项。

## 代码说明

- 我写的部分：模型参数与初始化、流式回调、首字延迟和 decode 计时、Qwen3 对话模板、多轮历史拼接和 KV 缓存清理。
- 命令行框架、统计打印、CSV 输出和异步分支来自学习用的程序骨架；代码整理和本文档有 AI 辅助。
