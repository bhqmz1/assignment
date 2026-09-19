# Assignment 0：用 AI 学 AI —— 我的个人工作流

> 姓名：严晨杰　学号：2024591027　GitHub：[@bhqmz1](https://github.com/bhqmz1)　日期：2026-09-19
>
> 仓库：`bhqmz1/assignment`　·　提交 tag：`assignment-zero`

## 1. 选了哪些工具，为什么

我最后固定下来的组合分三层：

| 层次 | 工具 | 为什么选它 |
| --- | --- | --- |
| 会思考的模型 | DeepSeek（`deepseek-v4-flash` / `deepseek-v4-pro`） | 概念澄清快，适合问"我到底卡在哪"；写东西时打磨措辞也顺手，而且成本可控 |
| 能动手的智能体 | Codex 桌面版（Agent 形态，背后跑 DeepSeek） | 关键差别是它能读写本机文件、执行命令、直接操作 GitHub。对话式 AI 给我建议，它能真的把事做完并当场验证 |
| 手脚 | GitHub CLI（`gh`）+ `git` | 不是 AI 工具，但它是 AI 的手：登录、克隆私有仓库、加协作者、推送、打 tag |

选择逻辑很直接：学习里最难的不是"不知道概念"，而是"知道概念但做不出来"。纯对话式 AI 通常停在"你可以试试 X"；Agent 式 AI 能走到"我试了 X，报错是 Y，于是换成 Z，结果通过"。第二层的价值就在这段闭环里。

## 2. 如何配置与访问

这一节我花时间最多，收获也最大。分两件事：先把 Codex 装上、把背后回话的模型换成 DeepSeek，再让它能访问我的 GitHub。

### 2.1 装 Codex，把内置模型换成 DeepSeek

Codex 默认接的是 OpenAI 的模型，我改用 DeepSeek。做法是在 `~/.codex/config.toml` 里声明一个自定义 provider：

```toml
model_provider = "custom"
model = "deepseek-v4-flash"
model_reasoning_effort = "high"

[model_providers.custom]
name = "deepseek"
base_url = "https://api.deepseek.com"
wire_api = "responses"
requires_openai_auth = false
experimental_bearer_token = "<DeepSeek API Key>"
```

三个关键点，理解它们比记住配置本身更重要：

- `base_url` 指向 DeepSeek 的兼容端点，`wire_api = "responses"` 告诉 Codex 用 Responses 协议跟它对话。协议对得上，Codex 的工具调用、沙箱、界面就全都不用改。
- `requires_openai_auth = false` 的意思是"不再走 OpenAI 账号认证"，改用 Bearer token，也就是 DeepSeek 的 API Key。
- 另外配了一个模型目录文件（`model_catalog_json`），把 DeepSeek 的模型名映射到 Codex 认识的模型元数据上，于是我能像切官方模型一样在 `deepseek-v4-flash` 和 `deepseek-v4-pro` 之间切换。

我借助 cc-switch 这类配置切换工具管理这份文件：切换供应商时它自动改写配置并生成模型目录，省掉了手改 TOML、以及切回官方模型时忘记备份的麻烦。

换完的效果我很喜欢：**界面、工具链、工作流都没变，变的只是背后回话的模型。** 这份报告本身，就是在换成 DeepSeek 之后的 Codex 里写完的。

### 2.2 让它能访问我的 GitHub

仓库是私有的，所以先用 `gh auth login --web` 走设备码登录：终端给出一次性验证码，我在浏览器里授权，不用手输密码或 token。之后 AI 用 token 完成克隆、推送。真正花时间的是三个环境坑，都不是"AI 不够聪明"，而是环境本身有问题：

1. **TLS 握手失败。** 系统 git 配的 `http.sslbackend=schannel` 在这台机器上报 `SEC_E_NO_CREDENTIALS`。靠一个公开仓库做对照实验，才确认网络是通的、坏的只是 TLS 栈，于是用 `-c http.sslBackend=openssl` 绕过。
2. **缺 remote helper。** 克隆报 `git: 'remote-https' is not a git command`，但 `ls-remote` 又能跑——helper 文件不在 git 的 exec-path 里，显式设置 `GIT_EXEC_PATH` 后恢复。
3. **凭据助手静默退出。** 用 `gh auth git-credential` 作 credential helper，git 直接以退出码 128 结束、没有任何报错；把 token 放进 `http.extraHeader` 就正常了。

另外沙箱默认关闭网络，每次访问外部服务都要显式申请权限。这个限制反而让我养成一个习惯：动手之前先确认"我现在到底有没有权限做这件事"。

## 3. 测试了哪些任务

- **问答与概念澄清**：git 的 TLS 后端是怎么回事、remote helper 的查找路径、credential helper 的调用协议。这类问题适合直接问，不用去翻文档。
- **编码与调试**：把报错原文交给 AI，它给出最小验证命令，我执行、回贴结果，再进下一步。整个过程是"改一个变量、验证一次"的节奏，而不是一次给一大段脚本。
- **写作**：这份报告本身就是人机协作的产物——我先定结构和要点，让 AI 起草，我再逐段改成自己的语气。
- **仓库运维**：给两位协作者发邀请（`heiyue49`、`qianwangsh`），提交并推送报告，最后打上 `assignment-zero` tag。

## 4. 什么有效、什么无效、什么让我意外

**有效的做法**

- 贴**完整报错原文**，而不是转述。转述会丢掉最关键的那一行。
- 要求它给"可执行的最小验证命令"。能跑到输出，才算真的诊断。
- 先做只读排查，确认原因之后再改动，避免手一抖就把环境搞乱。
- 一次只推进一步，每步都有可验证的结果。

**无效的做法**

- 笼统地问"为什么 git 连不上？"，得到的是通用排查清单，几乎没用。原因不是 AI 不行，是我没给它诊断所需的信息。
- 一次性丢一个大目标（"帮我把作业做完"），AI 容易在细节上跑偏，而且我失去了对过程的掌控。
- 把 AI 说"成功了"当成结论。有一次克隆命令退出码是 1 却几乎没输出，是回头去看退出码和实际文件才发现的。

**让我意外的三点**

1. AI 会设计对照实验。它没有一上来就改配置，而是先用公开仓库判断"到底是网络问题还是 TLS 问题"，这个思路我自己没想到。
2. AI 会直接否掉我的假设。我原本想生成 SSH 密钥，它先测了连通性，发现这个环境根本不放行 SSH，明确说这条路走不通——省了我半小时。
3. 真正的瓶颈几乎从来不是模型的智力，而是环境的细节。AI 有相当一部分价值，是"耐心地一条条排除"，而这恰好是我自己最容易烦躁放弃的地方。

## 5. 未来如何把 AI 融入学习

- **当助教和结对伙伴，不当答案机。** 所有它给的东西都要能被验证：命令的退出码、文件是否真的存在、远端 tag 是否真的打上了。
- **固定一个三步流程。** 自己先写一版思路 → 让 AI 挑战它、找反例 → 我再定稿。结论必须由我点头，不能被它顺手带走。
- **保留判断权。** 遇到"看起来对但其实不对"的结论（比如上面那个静默失败的克隆），要追问证据而不是接受结论。
- **把过程留下来。** 代码和报告都放在 GitHub 上，形成可回溯的学习记录——这个仓库本身就是这条原则的第一次实践。

## 6. 声明

本报告由我主导、AI 协助起草完成：选题、结构、要点和最终判断由我负责，措辞和排版借助了 AI，文中所有技术细节都来自本人实际操作并经过验证。
