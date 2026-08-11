# DIO-Agent 思路在 ProgramBench 中的当前实现

本文档记录 IO2Code/DIO-Agent 的演化思想如何迁移到 ProgramBench，并说明当前代码、运行流程、实验脚本和已知限制。

目标不是把 ProgramBench 改成 IO2Code 的单文件任务，而是在 ProgramBench 原生任务形态上做演化搜索：

```text
base-style SWE-agent candidate -> submission.tar.gz -> trajectory-derived self-tests -> selection -> final eval
```

ProgramBench 的核心约束仍然保持不变：

- 推理阶段只能访问 `task_cleanroom` 镜像中的黑盒 `./executable` 和文档；
- 候选解必须是完整项目，最终以 `submission.tar.gz` 提交；
- 评测阶段在 `task` 镜像中运行 `compile.sh`，要求产出 `./executable`；
- hidden tests 只在最终 `programbench eval` 阶段使用，不能用于推理阶段候选选择。

## 继承 DIO-Agent 的部分

DIO-Agent 可迁移到 ProgramBench 的主要是搜索策略，而不是 IO2Code 的单文件候选表示：

- 多 island population；
- parent / inspiration 采样；
- elite、exploration、exploitation 选择；
- 每个候选的 metrics；
- trajectory / artifacts 记录；
- checkpoint resume；
- 用候选生成过程中产生的黑盒 I/O 做 inference-time validation signal。

当前实现已经落地的部分：

- 多 island；
- 默认 base-style candidate generator；
- 可选 cheap OpenRouter mutator；
- project candidate store；
- `submission.tar.gz` 导出；
- mini-swe-agent `.traj.json` 保存；
- 从 trajectory 抽取黑盒 self-tests；
- 编译候选并重放 self-tests；
- `accuracy * coverage_weight` 作为 `combined_score`；
- 把 parent project 以只读目录挂载给下一轮 base-style mini-swe-agent；
- 把 parent `AGENT_REPORT.md`、metrics、self-test replay I/O 摘要注入下一轮 prompt；
- 新增 `dio-agent-guided` strategy：在 staged 基础上，每个 stage 先生成互补 plans，再让各 island 按分配计划演化；
- `evolution.jsonl` 记录；
- 最终 ProgramBench eval；
- benchmark 脚本和时间统计。

仍未实现或只做了轻量版本的部分：

- MAP-Elites feature grid；
- island migration；
- parent self-test replay 摘要目前只取前若干条，尚未 fail-first 排序；
- 更鲁棒的 CLI 输出比较，例如 stdout/stderr 时序规范化或语义比较。

## 当前代码入口

核心文件：

```text
src/programbench/cli/evolve.py
src/programbench/evolve/runner.py
src/programbench/evolve/llm_providers.py
src/programbench/evolve/openrouter_mutator.py
scripts/run_programbench_experiments.sh
scripts/run_programbench_base.sh
scripts/run_programbench_evolve.sh
```

命令入口：

```bash
programbench evolve run <instance_id>
programbench evolve openrouter mutate
scripts/run_programbench_experiments.sh
```

LLM provider 目前支持两种模型名前缀：

- `openrouter/<model>`：沿用 OpenRouter；
- `alternative/<model>`：走 OpenAI-compatible `/chat/completions`，默认 base URL 为 `http://34.219.48.56:8080/api/v1`，API key 从 `ALTERNATIVE_API_KEY` 读取。

`programbench evolve run` 现在默认使用 base-style generator：

```bash
programbench evolve run <instance_id> \
  --candidate-generator base \
  --iterations 10 \
  --islands 3 \
  --base-stage-iterations 3,3,4 \
  --base-stage-step-limits 150,200,250 \
  --base-model alternative/deepseek-v4-pro \
  --output-dir <evolve-output-dir>
```

旧的 cheap mutator loop 仍保留为可选路径：

```bash
programbench evolve run <instance_id> \
  --candidate-generator cheap \
  --iterations 20 \
  --islands 3 \
  --mutation-command '<repo>/.venv/bin/programbench evolve openrouter mutate --model alternative/deepseek-v4-pro' \
  --probe-command './executable --help || true' \
  --output-dir <evolve-output-dir>
```

## 两个对比方法

### Base：单次 mini-swe-agent baseline

ProgramBench README 中的 baseline 是一次 `mini-extra programbench` run：

```bash
mini-extra programbench \
  --filter '^<instance_id>$' \
  --output <base-output-dir> \
  --model openai/deepseek-v4-pro \
  --model-class litellm
```

直接运行 `mini-extra` 时需要自行设置：

```bash
OPENAI_API_KEY="$ALTERNATIVE_API_KEY" \
OPENAI_API_BASE="http://34.219.48.56:8080/api/v1" \
mini-extra programbench ...
```

通过 `programbench evolve run --base-model alternative/deepseek-v4-pro` 或实验脚本运行时，上述环境变量会自动由 `ALTERNATIVE_API_KEY` 映射。

它会：

1. 启动 `programbench/<instance>:task_cleanroom`；
2. 让 agent 在 cleanroom 容器中探索 `./executable` 和文档；
3. agent 自主运行 bash 命令、写文件、编译、调试；
4. agent 提交后，mini-swe-agent 保存 `<instance_id>.traj.json`；
5. mini-swe-agent 打包 `<output>/<instance_id>/submission.tar.gz`；
6. 脚本再调用 `programbench eval` 做最终打分。

Base 的候选选择机制很简单：agent 最终交出的版本就是唯一版本。

### Evolve：多次 base-style candidates + trajectory self-tests

当前 evolve 默认不再是单轮 OpenRouter 文件重写，而是每个 candidate 都运行一次完整 mini-swe-agent / ProgramBench baseline-style candidate generation。

当前默认流程：

```text
for stage in [(3 iterations, 100 steps), (3 iterations, 200 steps), (4 iterations, 300 steps)]:
  -> initialize stage islands
     - stage 1 starts empty
     - later stages seed every island with the previous stage best candidate
  -> if parent exists, mount parent project read-only at /programbench_parent
     and append parent context to the mini-swe-agent task prompt
  -> run mini-extra programbench for each base-style candidate
  -> collect submission.tar.gz and <instance_id>.traj.json
  -> extract executable-running bash calls from trajectory
  -> compile candidate submission in task_cleanroom-like container
  -> replay trajectory-derived self-tests on candidate executable
  -> exact-match returncode/output/exception_info
  -> add trajectory-derived self-tests to the cumulative IO sample pool
  -> at stage end, replay every stage candidate on the cumulative IO sample pool
  -> compute accuracy, coverage_weight, combined_score from the shared pool
  -> record artifacts and evolution trace
  -> select stage best by pooled combined_score
select final best from all real stage candidates
```

其中 self-test 来源是 mini-swe-agent 在 cleanroom 中正常运行过的黑盒命令，不读取 hidden tests，因此属于 benchmark-clean signal。

staged strategy 会维护一个跨 stage 继承的 `io_sample_pool.json`：每个 candidate 生成时仍保存自己的 `trajectory_self_tests.json`，但每个 stage 结束时会把到目前为止所有 candidate 的 trajectory self-tests 按 command 去重取并集，并用这个累积样例池重新统一评分本 stage 的 candidates。下一 stage 的 parent 选择、parent feedback、最终 stage best 都基于这个共享样例池上的 `candidate_metrics.json`，避免不同 candidate 用不同 self-tests 评分导致跨 stage 选择噪声过大。

这个 stage-wise 版本更贴近 IO2Code/DIO-Agent 实验脚本中的 `best_only` interstage initialization：上一 stage 的 best candidate 会作为下一 stage 每个 island 的初始 population 成员。当前 ProgramBench base-style generator 仍然是一次完整 mini-swe-agent run；如果存在 parent，runner 会为这次 run 生成一个临时 mini-swe-agent config，把 parent project 只读挂载到容器内 `/programbench_parent`，并在 ProgramBench 原始 task prompt 末尾追加 parent context。这个 context 包含 parent id、父代真实 metrics、`AGENT_REPORT.md`、以及 parent self-test replay 中的 expected/actual I/O 摘要。prompt 中会建议 agent 在有帮助时执行：

```bash
cp -a /programbench_parent/. .
```

这样后续 iteration 不再只能从 lineage 里知道 parent，而是可以直接基于父代完整项目继续开发。

### `dio-agent-guided`：stage 级计划分流

`dio-agent-guided` 是在当前 staged DIO-style strategy 上增加的一层 prompt-level guidance。它不改变候选评分和筛选逻辑：trajectory-derived self-tests、跨 stage `io_sample_pool.json`、stage best 选择、最终 submission 选择都沿用 staged。

区别在于每个 stage 开始时，runner 会先基于共同的 parent context / error feedback 生成一组互补 plan，然后把这些 plan 分配给各个 island。这样每个 island 看到的是同一个 initial task + parent error feedback + 自己的 plan，而不是在一次 run 里同时收到“修 parent 错误”和“不要模仿前一个 island”的冲突指令。

```text
for each stage:
  -> determine the common stage seed
     - stage 1: default empty ProgramBench workspace
     - later stages: previous stage best mounted as /programbench_parent
  -> generate stage_<n>_guided_plans.json / .md
     - plans are based on the shared task plus parent metrics, report, and self-test replay
     - plans preserve already-passing parent behavior while targeting different gaps
  -> each island runs from the same common stage seed
     - prompt includes the original ProgramBench task
     - prompt includes parent context when a parent exists
     - prompt includes only that island's assigned plan
  -> stage end still rescoring all candidates on the cumulative IO pool
```

这个设计借用了 HypoQ/IO2Code 中“显式维护假设差异”的思想，但不引入额外 active query loop。对于 later stages，所有 island 仍共享上一 stage best 作为 stage seed；guided prompt 只负责给它们分配不同的修复/探索重点，不再把前面 island 的总结注入后续 island。

每个 guided candidate 会额外保存：

```text
candidates/<candidate_id>/
  guided_context.md             # 注入 prompt 的本 island 分配计划
  guided-mini-swe.yaml          # 临时 mini-swe-agent config
  project/
    DIO_GUIDED_SUMMARY.md       # agent 自己写的复原思路总结，供人工复盘使用
```

如果 stage plan 的 LLM 调用超时、HTTP 失败或返回不可解析 JSON，runner 会写入 `stage_<n>_guided_plans_error.txt`，然后回退到内置默认 plans 继续运行，避免已完成 candidate 因辅助 planning 调用失败而整题退出。

当模型名形如 `openrouter/...` 时，脚本和 evolve runner 会自动使用 mini-swe-agent 的 `openrouter` model class，并把传给 OpenRouter 的模型名去掉 `openrouter/` 前缀。这样 mini-swe-agent 的 progress bar 能直接读取 OpenRouter response 中的 `usage.cost`，避免 LiteLLM 本地 cost registry 识别不了新模型而一直显示 `$0.00`。

当前抽取逻辑只保留真正运行 `./executable` 或 `/workspace/executable` 的 bash command。像 `file ./executable` 这种只是检查文件、没有运行黑盒 CLI 的命令不会被当作 self-test。

### 0616 staged run 诊断

`output/evolve-10-base-style-deepseek-v4pro-0616` 暴露了当前 staged design 的几个重要问题。

第一题 `abishekvashok__cmatrix.5c082c6` 的时间并不是由 step limit 总和线性决定的。base run 的 `step_limit=1000`，但实际只用了约 65 次 model calls / 75 个 actions，inference 约 1587 秒。`100,200,300` staged run 虽然每个 candidate 都没有跑满 limit，但一共跑了 10 个完整 mini-swe-agent candidates，累计约 756 次 model calls / 933 个 actions，inference 约 13409 秒。因此 evolve 比 base 慢的主要原因是“10 次完整 agent run 顺序叠加”，不是“step limit 从 1000 增加到 2100”。

`100,200,300` 仍然会影响质量。mini-swe-agent 的 ProgramBench prompt 在 `step_limit - n_model_calls < 20` 时会提示模型尽快 wrap up 并提交。第一 stage 的一些 candidates 虽然没有硬撞上 `100` step limit，但已经接近低步数提醒区间，因此模型会更早收尾。第一题中：

```text
base 0615:                 final score 0.8336
evolve 0616, 100/200/300:  final score 0.7477
evolve old, 200/500/1000: final score 0.9532
```

更关键的是，当时的 stage 间继承还很弱。后续 stage 的 candidate 目录会有 `parent_feedback.md`，`evolution.jsonl` 也会记录 `parent_id`、`stage` 和 `stage_iteration`，但 mini-swe-agent 的 ProgramBench prompt 没有读取这些文件或环境变量。实际 trajectory 中也基本看不到 `parent_feedback`、`PROGRAMBENCH_PARENT` 或 previous candidate 内容。这说明 0616 版本主要是在 population / lineage / selection 层面继承，而不是让 agent 在 prompt 或 workspace 中真正看到上一 stage 的代码、失败 self-tests 或高价值 I/O。当前实现已经把 parent project 以只读 mount 传给下一轮，并把 parent context 注入 prompt，但它仍然不是同一个 agent session 的连续开发。

0616 版本还暴露过一个 selection 层面的风险：当时默认更接近 IO2Code 的 `stage4_best`，最终只从最后 stage population 选 best。对于 ProgramBench 当前较噪的 trajectory self-test signal，这可能选掉早期 stage 中 self-test 更高、hidden eval 也可能更好的候选。当前实现已改为从所有真实 stage candidates 中选最终 best。

## Candidate Artifacts

每个 base-style candidate 会保存：

```text
<output-dir>/<instance_id>/
  submission.tar.gz
  evolution.jsonl
  io_sample_pool.json              # staged base strategy only, cumulative trajectory-derived IO pool
  submissions/
    <candidate_id>.tar.gz
  candidates/
    <candidate_id>/
      submission.tar.gz
      <instance_id>.traj.json
      parent_context.md              # child candidate only, if parent exists
      parent_feedback.md             # same context, retained for compatibility
      parent-mini-swe.yaml           # temporary config that injects parent context/mount
      trajectory_self_tests.json
      candidate_self_tests.json
      candidate_metrics.json
      project/
        .programbench/
          trajectory_self_tests.json
          candidate_self_tests.json
          candidate_metrics.json
```

`candidate_metrics.json` 主要字段：

```json
{
  "combined_score": 0.9,
  "accuracy": 0.9,
  "coverage_weight": 1.0,
  "resolved": 18,
  "total": 20,
  "io_pool_total": 20,
  "score_source": "io_sample_pool",
  "status": "ok"
}
```

`submission.tar.gz` 会从 project 重新打包，并过滤掉 `.git`、`executable`、`executable.bak` 等不应进入最终提交的工作区产物。

对子代 base-style candidate，`parent_context.md` / `parent_feedback.md` 会保存注入 prompt 的同一份 parent context，方便离线检查 agent 当时能看到什么。`parent-mini-swe.yaml` 会保留已有 mini-swe-agent Docker runtime args，例如 `--platform`、`--user`、memory/cpu 配置，再追加：

```text
-v <parent-project>:/programbench_parent:ro
```

因此子代 agent 可以读取父代项目，但不会修改父代 artifact。

## Self-test Scoring

当前 self-test scoring 使用 exact match：

- `returncode` 必须一致；
- 合并后的 command output 必须一致；
- `exception_info` 必须一致。

`combined_score` 不再等于单纯 `accuracy`，而是加入覆盖度项：

```text
combined_score = accuracy * coverage_weight
coverage_weight = min(1.0, log(1 + n_self_tests) / log(1 + coverage_target))
```

默认：

```text
--max-self-tests 20
--coverage-target 20
```

因此 3 条 self-tests 全过不会和 20 条 self-tests 全过同权。

一个当前已知的 scoring 局限是 stdout/stderr 顺序。比如某些命令形如：

```bash
./executable abc + 2; echo "exit: $?"
```

如果原始黑盒输出是：

```text
invalid integer
exit: 2
```

而候选因为 stderr/stdout buffering 得到：

```text
exit: 2
invalid integer
```

当前 exact match 会判失败。这个失败是有价值的 conservative signal，但后续也可以考虑对 shell 合并输出做更细粒度记录或规范化。

## Cheap Mutator Path

旧的 OpenRouter mutator loop 还保留，但现在明确是 cheap path，而不是默认主方法。

它适合：

- 低成本局部探索；
- debug self-test replay；
- 在已有 project candidate 上做 post-hoc mutation。

它不适合作为与 base 公平对比的主方法，因为它没有完整 mini-swe-agent 工具循环：

```text
empty or parent project
  -> runner fixed probes
  -> OpenRouter mutator emits fenced file blocks
  -> mutator may write .programbench/self_test_commands.txt
  -> runner compares black-box vs candidate outputs
```

cheap path 的 artifacts 主要在 project 内：

```text
.programbench/observations.json
.programbench/mutator_response.txt
.programbench/self_test_commands.txt
.programbench/self_tests.json
```

## 一键运行 Benchmark

推荐使用主脚本：

```bash
OPENROUTER_API_KEY="$OPENROUTER_API_KEY" \
scripts/run_programbench_experiments.sh \
  --output output/full-benchmark-deepseek-v4pro \
  --iterations 10 \
  --islands 3 \
  --base-stage-iterations 3,3,4 \
  --base-stage-step-limits 100,200,300 \
  --docker-cpus 10
```

脚本会依次运行：

1. `mini-extra programbench` baseline；
2. `programbench evolve run`，默认 `--candidate-generator base`；
3. `programbench evolve run --base-strategy alphaevolve` 可运行 IO2Code `benchmark_simple.py` 风格的 AlphaEvolve baseline；
4. 对两边 submission 分别执行 `programbench eval`；
5. 记录每个任务的 inference 时间、eval 时间、总时间、score 和 exit code。

如果只跑 base：

```bash
OPENROUTER_API_KEY="$OPENROUTER_API_KEY" \
scripts/run_programbench_base.sh \
  --slice 0:10 \
  --output output/base-10-deepseek-v4pro \
  --docker-cpus 10 \
  --docker-memory 8g
```

如果只跑当前 evolve 主方法：

```bash
OPENROUTER_API_KEY="$OPENROUTER_API_KEY" \
scripts/run_programbench_evolve.sh \
  --slice 0:1 \
  --output output/evolve-10-base-style-deepseek-v4pro-fix-0625-task1 \
  --iterations 10 \
  --islands 3 \
  --base-stage-iterations 3,3,4 \
  --base-stage-step-limits 150,200,250 \
  --docker-cpus 10 \
  --docker-memory 8g
```

```bash
export ALTERNATIVE_API_KEY="<your-alternative-api-key>"
scripts/run_programbench_evolve.sh \
  --slice 3:5 \
  --output output/evolve-10-base-style-deepseek-v4pro-fix-0712-task4-5 \
  --iterations 10 \
  --islands 3 \
  --base-stage-iterations 3,3,4 \
  --base-stage-step-limits 150,200,250 \
  --model alternative/deepseek-v4-pro \
  --evolve-model alternative/deepseek-v4-pro
```

如果只跑 AlphaEvolve baseline：

```bash
OPENROUTER_API_KEY="$OPENROUTER_API_KEY" \
scripts/run_programbench_evolve.sh \
  --slice 3:5 \
  --output output/alphaevolve-10-deepseek-v4pro-4-5-0622 \
  --evolve-generator base \
  --evolve-strategy alphaevolve \
  --iterations 10 \
  --islands 3 \
  --base-step-limit 200 \
  --docker-cpus 10 \
  --docker-memory 8g
```

如果只跑 Dio-agent-guided baseline：

```bash
export ALTERNATIVE_API_KEY="<your-alternative-api-key>"
scripts/run_programbench_evolve.sh \
  --slice 3:5 \
  --output output/guided-fix-dsv4pro-0711-task-4-5 \
  --evolve-generator base \
  --evolve-strategy dio-agent-guided \
  --iterations 10 \
  --islands 3 \
  --base-stage-iterations 3,3,4 \
  --base-stage-step-limits 150,200,250 \
  --resume \
  --eval-branch-timeout 120 \
  --model alternative/deepseek-v4-pro \
  --evolve-model alternative/deepseek-v4-pro
```

这个 baseline 不使用多 stage，不注入 parent self-test replay / error feedback。子代 mini-swe-agent 只能看到只读挂载在 `/programbench_parent` 的上一代 project，以及 parent 的 metrics 分数信息。

如果同一个输出目录中已有部分完成的 evolve candidates，可以续跑：

```bash
OPENROUTER_API_KEY="$OPENROUTER_API_KEY" \
scripts/run_programbench_evolve.sh \
  --slice 3:5 \
  --output output/alphaevolve-10-deepseek-v4pro-4-5-0621 \
  --evolve-generator base \
  --evolve-strategy alphaevolve \
  --iterations 10 \
  --islands 3 \
  --base-step-limit 200 \
  --docker-cpus 10 \
  --docker-memory 8g \
  --resume
```

如果想把续跑结果写入新目录，同时复用旧目录中的 checkpoint：

```bash
OPENROUTER_API_KEY="$OPENROUTER_API_KEY" \
scripts/run_programbench_evolve.sh \
  --slice 3:5 \
  --output output/alphaevolve-10-deepseek-v4pro-4-5-0622 \
  --resume-from output/alphaevolve-10-deepseek-v4pro-4-5-0621 \
  --evolve-generator base \
  --evolve-strategy alphaevolve \
  --iterations 10 \
  --islands 3 \
  --base-step-limit 200 \
  --docker-cpus 10 \
  --docker-memory 8g
```

checkpoint 以 `evolution.jsonl` 为准，只把同时具有 project、submission、trajectory 和 metrics 的 candidate 视为已完成。像终端中断时留下的半截 candidate 目录会保留在磁盘上，但不会进入 resume population，也不会计入已完成 iteration。

如果需要复现旧 cheap mutator：

```bash
OPENROUTER_API_KEY="$OPENROUTER_API_KEY" \
scripts/run_programbench_evolve.sh \
  --slice 0:10 \
  --output output/evolve-10-cheap-mutator \
  --evolve-generator cheap \
  --iterations 20 \
  --islands 3
```

脚本的关键参数：

```text
--model MODEL              base baseline 的 mini-swe-agent model
--evolve-model MODEL       evolve base-style candidates 的 mini-swe-agent model
--alternative-base-url URL alternative/* 的 OpenAI-compatible base URL
--alternative-api-key-env ENV
                           alternative/* 的 API key 环境变量，默认 ALTERNATIVE_API_KEY
--evolve-generator NAME    base 或 cheap，默认 base
--evolve-strategy NAME     staged、dio-agent-guided 或 alphaevolve，默认 staged
--iterations N             evolve candidate 数，默认 10
--islands N                stage 内 island 数，默认 3
--base-step-limit N        单 stage base strategy 的 mini-swe-agent step limit，
                           默认 200
--base-stage-iterations CSV
                           base-style stage iteration 数，默认 3,3,4
--base-stage-step-limits CSV
                           base-style stage step limit，默认 100,200,300
--base-config PATH         额外 mini-swe-agent config，可重复
--docker-platform PLATFORM Mac 上常用 linux/amd64
--eval-branch-timeout N    最终 eval 每个 test branch 的 hard timeout，
                           默认 900；超时会把该 branch 标成 not_run 并清理容器
--evolve-inner-eval        debug only，对每个 candidate 跑 hidden eval，不用于正式 benchmark
--resume                   从当前 output 中已完成的 evolve candidates 续跑
--resume-from DIR          从另一个 benchmark output root 读取 evolve checkpoint
```

## 输出结构

完整 benchmark 输出：

```text
output/full-benchmark-deepseek-v4pro/
  instances.txt
  timing.csv
  summary.jsonl
  mini-swe-docker-runtime.yaml
  base-mini-swe/
    <instance_id>/
      submission.tar.gz
      <instance_id>.traj.json
      <instance_id>.eval.json
  evolve-dio/
    <instance_id>/
      submission.tar.gz
      <instance_id>.eval.json
      evolution.jsonl
      submissions/
      candidates/
```

`timing.csv` 字段：

```text
method,instance,inference_seconds,eval_seconds,total_seconds,score,exit_code,run_dir,eval_json
```

其中：

- `inference_seconds`：agent 生成 submission 的时间；
- `eval_seconds`：最终 `programbench eval` 的时间；
- `total_seconds`：二者总和；
- `score`：从 `<instance_id>.eval.json` 读取的 ProgramBench score；
- `exit_code`：该方法在该任务上的退出码。

## 先跑一个任务

只跑第一个 instance：

```bash
OPENROUTER_API_KEY="$OPENROUTER_API_KEY" \
scripts/run_programbench_experiments.sh \
  --slice 0:1 \
  --output output/smoke-benchmark \
  --iterations 1 \
  --islands 1
```

指定某个 instance：

```bash
OPENROUTER_API_KEY="$OPENROUTER_API_KEY" \
scripts/run_programbench_experiments.sh \
  --filter '^testorg__calculator\.abc1234$' \
  --output output/one-task \
  --iterations 0 \
  --islands 1
```

只跑 base：

```bash
scripts/run_programbench_experiments.sh --slice 0:1 --skip-evolve
```

只跑 evolve：

```bash
scripts/run_programbench_experiments.sh --slice 0:1 --skip-base
```

## Mac / Docker 注意事项

Mac 可以运行 Linux 容器，但 Apple Silicon 上经常需要注意镜像架构：

- Docker Server 通常是 `linux/arm64`；
- ProgramBench 官方镜像主要是 `linux/amd64`；
- 脚本检测到 arm64 Docker Server 时，会默认设置 `DOCKER_DEFAULT_PLATFORM=linux/amd64`，并给 mini-swe-agent Docker run args 加 `--platform linux/amd64`；
- 在 Apple Silicon 上跑 amd64 会显著变慢。

可以显式指定：

```bash
scripts/run_programbench_experiments.sh \
  --slice 0:1 \
  --docker-platform linux/amd64
```

也可以在本地测试镜像只有 arm64 时关掉：

```bash
scripts/run_programbench_experiments.sh \
  --filter '^testorg__calculator\.abc1234$' \
  --docker-platform ''
```

本地 `testorg__calculator.abc1234` smoke 还暴露了一个特殊点：该测试镜像没有 `agent` 用户，因此官方 benchmark 的 Docker config 不一定能直接用于这个本地测试镜像。真实官方任务镜像通常应继续使用 `--user agent`。

## Blob 和镜像准备

最终评测需要 test blobs。可以预下载：

```bash
programbench blob sync
```

或者设置已有 blob 目录：

```bash
export PROGRAMBENCH_BLOB_DIR=/path/to/ProgramBench-Tests
```

完整 benchmark 会使用：

```text
programbench/<instance>:task_cleanroom  # 推理阶段
programbench/<instance>:task            # 评测阶段
```

如果网络或 Docker Hub 慢，建议提前 pull，或者在 Linux x86_64 服务器上跑。

## Smoke Run 观察

已经用 `testorg__calculator.abc1234` 做过一次完整 base-style evolve smoke：

```bash
.venv/bin/programbench evolve run testorg__calculator.abc1234 \
  --candidate-generator base \
  --iterations 0 \
  --islands 1 \
  --base-model openrouter/deepseek/deepseek-v4-pro \
  --max-self-tests 20 \
  --coverage-target 20 \
  --docker-cpus 4 \
  --output-dir output/smoke-base-evolve-testorg/evolve-native-rerun
```

由于本地 testorg 镜像是 arm64 且没有 `agent` 用户，实际 smoke 使用了一个仅用于本地测试的 mini-swe-agent Docker config：不加 `--platform linux/amd64`，也不加 `--user agent`。

观察结果：

```text
Best candidate: seed-0
Score: 0.900
Self-tests: 18/20 exact-match
```

该 run 说明当前流程已经能端到端完成：

1. 启动 cleanroom；
2. mini-swe-agent 自主探索黑盒；
3. 保存 `.traj.json`；
4. 保存并清理 `submission.tar.gz`；
5. 从 trajectory 抽 self-tests；
6. 编译候选；
7. 重放 self-tests；
8. 写出 `candidate_metrics.json` 和 `evolution.jsonl`。

这次 smoke 还暴露并修复了两个问题：

- `file ./executable` 这类非运行命令原先会被误抽为 self-test，现在已过滤；
- mini-swe-agent workspace tar 原先包含 `.git`、`executable`、`executable.bak`，现在 base candidate 会重新打干净 submission。

最终 `programbench eval` 也用临时本地 blob 跑通过；功能测试本身 passed。由于临时 blob 的 JUnit test name 带 `eval.` 前缀，与 `tests.json` 名称不一致，eval summary 中同时出现 passed 和 missing，分数不能作为正式 benchmark 结果，只能说明 eval execution path 可用。

## 0615 Cheap Mutator 实验记录

旧 cheap mutator 版本曾在前 10 题上得到：

```text
Base mean score:    0.544
Cheap evolve mean:  0.353
```

逐题看，cheap evolve 只在 `alexpovel__srgn` 和 `antonmedv__walk` 上超过 base；多数任务下降，`alecthomas__chroma` 的 evolve run 还出现 inference failure。

更关键的诊断是：很多 cheap-mutator 候选在推理时 self-test 上已经达到 1.0，但最终 ProgramBench eval 很低。例如：

```text
ajeetdsouza__zoxide:       self-test 1.0 on 4 tests -> final 0.127
altdesktop__i3-style:      self-test 1.0 on 3 tests -> final 0.220
ammarabouzor__tui-journal: self-test 1.0 on 4 tests -> final 0.335
antonmedv__fx:             self-test 1.0 on 3 tests -> final 0.198
```

这说明当时的 self-test coverage 太弱，候选容易通过少量由 mutator 自己提出的命令，但覆盖不到真实测试中的大部分行为。

这也是当前实现改成 base-style generator + trajectory-derived self-tests 的原因。

## 当前实现局限

当前版本已经从“计划”变成“可运行实现”，但仍是 MVP：

- 每个 candidate 都是完整 mini-swe-agent run，因此成本明显高于 cheap mutator；
- stage-wise 继承已经能把 parent project 和 parent context 注入下一轮 mini-swe-agent，但仍然是“一次新的 agent run 读取父代项目”，不是在同一个容器/session 中无缝继续；
- parent self-test replay 会 fail-first 展示更多 expected/actual I/O；
- interstage seed 为避免旧 stage score 压过当前 stage，会使用 `selection_score = -1e9` 作为筛选占位；展示给模型的 parent context 会过滤这个占位，并保留真实 `combined_score` / `parent_combined_score`；
- 当前最终选择会从所有真实 stage candidates 中选 best，而不是只看最后 stage population；
- 较小 step limit 不一定会硬截断 agent，但会触发 mini-swe-agent 的低步数 wrap-up 提醒，从而改变模型探索/实现策略；
- 最终 `programbench eval` 现在有 branch-level hard timeout；如果某个 submission 在 pytest 中留下无法回收的挂起子进程，该 branch 会被标成 `run_tests_timeout` / `not_run`，并清理对应 Docker container，避免阻塞后续 instance；
- self-test extraction 只做 bash command 文本级过滤；
- exact match 对 stdout/stderr buffering 很敏感；
- 没有 migration、MAP-Elites feature grid；
- cheap mutator 仍可用，但只是可选低成本路径，不再是主实验方法。

后续优先级：

1. parent self-test replay 摘要改成 fail-first，优先展示失败 I/O，再用通过样例补足上下文；
2. 进一步减少“从头跑”的成分，例如让 agent 默认复制父代 project 或直接在父代 project 的可写副本上启动；
3. 记录 stdout/stderr 分离输出，降低合并输出顺序导致的误判；
4. 增强 checkpoint，比如记录参数兼容性检查和恢复半截 mini-swe-agent run 的能力；
5. 增加 migration、MAP-Elites feature grid；
