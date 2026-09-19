# Assignment 0：用 AI 学 AI

本仓库是「用 AI 学 AI」课程 Assignment 0 的提交内容。

## 目录

| 文件 | 说明 |
| --- | --- |
| [`Assignment-0-用AI学AI.md`](./Assignment-0-用AI学AI.md) | 提交报告：工具选择、配置与访问方式、任务测试、有效与无效的实践、未来的学习计划 |

## 提交信息

- 仓库：`bhqmz1/assignment`（私有）
- 标签：`assignment-zero`
- 协作者：[@heiyue49](https://github.com/heiyue49)、[@qianwangsh](https://github.com/qianwangsh)

## 报告要点

1. **工具选择**：DeepSeek 提供模型能力，Codex 桌面版（Agent 形态）负责真正动手——读写文件、执行命令、操作 GitHub。
2. **配置与访问**：在 `~/.codex/config.toml` 里把 Codex 的模型换成 DeepSeek（自定义 provider + `api.deepseek.com`）；GitHub 用 `gh` 设备码登录，并解决了 git 的 TLS 后端、`remote helper` 缺失、credential helper 静默失败三个环境问题。
3. **任务测试**：概念问答、编码与调试、写作、仓库运维。
4. **经验**：贴完整报错原文、要求最小验证命令、先只读排查再改动；一次只推进一步。
5. **未来计划**：先自己写方案，再让 AI 挑战，最后由自己定稿；所有结论都要能被验证。
