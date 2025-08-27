from contextlib import AsyncExitStack
from mcp import StdioServerParameters, ClientSession
from mcp.client.stdio import stdio_client
import sys, asyncio
from dotenv import load_dotenv
from argparse import ArgumentParser
load_dotenv()
import traceback
from openai import OpenAI
import json
import os

"""
1、启动客户端
2、连接服务端
3、回收服务端资源
"""


class MCPClient(object):
    def __init__(self):
        self.session = None
        # 输入输出流
        self.stdio, self.write = None, None
        self.exit_stack = AsyncExitStack()

        self.model = os.getenv("MODEL")
        self.client = OpenAI(
            api_key=os.getenv("API_KEY"),
            base_url=os.getenv("BASE_URL"),
        )

    async def cleanup(self):
        # 回收资源
        await self.exit_stack.aclose()

    async def chat(self):
        print("【q退出】")
        while True:
            try:
                query = input("请输入你的问题：")
                if query.lower() == "q":
                    break

                response = await self.process_query(query)
                print(f"结果{response}")
            except Exception as e:
                traceback.print_stack()
                print(f"错误：{str(e)}")

    async def process_query(self, query):
        messages = [{"role": "user", "content": query}]
        tools_info = await self.session.list_tools()
        # 转换成 function call 格式
        available_tools = [{
            "type": "function",
            "function": {
                "name": tool.name,
                # 函数的注释描述
                "description": tool.description,
                # 输入格式
                "input_schema": tool.inputSchema
            }
        } for tool in tools_info.tools]

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=available_tools
        )
        content = response.choices[0]
        if content.finish_reason == "tool_calls":
            tool_call = content.message.tool_calls[0]
            tool_name = tool_call.function.name
            tool_args = json.loads(tool_call.function.arguments)

            # 执行工具
            result = await self.session.call_tool(tool_name, tool_args)
            print(f"工具名称:{tool_name}，参数:{tool_args}\n 结果：{result}")

            messages.append(content.message.model_dump())

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result.content[0].text
            })

            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
            )
            return response.choices[0].message.content
        return content.message.content

    async def connect_server(self, server_script_path):
        if not server_script_path.endswith(".py"):
            ValueError("服务端的脚本必须是python文件，请先检查")

        # 创建启动服务端的参数
        server_params = StdioServerParameters(
            command="python",
            args=[server_script_path],
            env=None
        )
        # 启动服务
        self.stdio, self.write = await self.exit_stack.enter_async_context(stdio_client(server_params))
        self.session = await self.exit_stack.enter_async_context(ClientSession(self.stdio, self.write))
        # 初始化
        await self.session.initialize()
        response = await self.session.list_tools()

        print("服务端连接成功，服务端支持一下工具：", [tool.name for tool in response.tools])

parse = ArgumentParser(description=__doc__)
parse.add_argument(
    "--server_script", type=str, default="server.py",
)
args = parse.parse_args()
async def main():
    # teminal 传入命令 python client.py server.py
    # sys.argv=['client.py', 'server.py']，相当于接收了这两个文件
    client = MCPClient()
    try:
        await client.connect_server(args.server_script)
        await client.chat()
    finally:
        await client.cleanup()
    print("over")


if __name__ == '__main__':
    import sys

    sys.stdout.reconfigure(encoding='utf-8')
    asyncio.run(main())
