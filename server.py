from mcp.server.fastmcp import FastMCP
from main import RecipeRAGSystem
mcp = FastMCP("rag")

# 创建RAG系统
rag_system = RecipeRAGSystem()


# 初始化系统
rag_system.initialize_system()
# 构建知识库
rag_system.build_knowledge_base()
response = rag_system.search_relevant_docs("如何制作牛排")

@mcp.tool()
async def rag_query(query):
    """
    提供做菜的详细教程
    :param query:
    :return:
    """
    response = rag_system.search_relevant_docs(query)
    return response

async def search_demo():
    query = "牛排怎么制作"
    response = await rag_query(query)
    print("response:",response)

if __name__ == '__main__':
    import sys

    sys.stdout.reconfigure(encoding='utf-8')
    # import asyncio
    # asyncio.run(search_demo())
    mcp.run(transport="stdio")