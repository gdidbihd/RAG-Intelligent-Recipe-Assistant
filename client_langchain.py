
from langgraph.prebuilt import create_react_agent
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
import asyncio
import os
from langchain_core.output_parsers import StrOutputParser

from langchain_mcp_adapters.client import MultiServerMCPClient


llm = ChatOpenAI(
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model="qwen-plus",
        api_key="sk-26ffd467b9184b4d93811087d689a6b4"
    )
client = MultiServerMCPClient({
    "cook_rag": {
        "command": "python",
        "args": ["server.py"],
        "transport": "stdio",
    },
})
async def main():
    tools = await client.get_tools()

    agent = create_react_agent(llm, tools)
    parser = StrOutputParser()
    response = await agent.ainvoke({"messages": "西红柿炒鸡蛋怎么做?"})

    print(parser(response))


asyncio.run(main())
