# RAG 智能菜谱助手（基于 Model Context Protocol 服务化检索）
## 项目简介

本项目基于 LangChain 构建 RAG（Retrieval-Augmented Generation） 智能菜谱助手，实现菜品推荐、详细制作步骤查询、食材检索等功能。
通过 Model Context Protocol (MCP) 将检索模块服务化，并使用 Qwen3-8B 大模型结合 LMDeploy 完成本地高性能推理。
项目设计了 多检索融合算法 与 父子文档策略，显著提升了检索精度与生成完整性。

## 核心功能

- 菜谱智能问答：支持菜品推荐、详细制作步骤解析、食材检索与替换建议

- 高性能大模型推理：基于国产开源大模型 Qwen3-8B，使用 LMDeploy 实现本地化推理

- MCP 服务化检索：将 FAISS 向量检索封装为 MCP 服务，实现检索与生成解耦

- 多检索融合：采用 RRF (Reciprocal Rank Fusion) 融合向量检索与 BM25 检索，兼顾语义理解与精确匹配

- 父子文档机制：设计“小块检索，大块生成”策略，在提高检索精度的同时保证生成内容完整性

## 技术架构

- 大模型框架：LangChain

- 推理引擎：Qwen3-8B + LMDeploy（本地推理部署）

- 检索引擎：FAISS（向量检索）+ BM25（关键词检索）

- 检索封装：Model Context Protocol (MCP)

- 开发语言：Python 3.12

## 快速开始

- 本地部署Qwen3-8B模型
  ```bash
  lmdeploy serve api_server /home/biiteam/Storage-3.5T/ZJ/LLaMA-Factory/download/Qwen/Qwen3-8B --tool-call-parser qwen3 --reasoning-parser qwen-qwq
  ```

- 启动主程序
  ```bash
  python client.py
  ```
