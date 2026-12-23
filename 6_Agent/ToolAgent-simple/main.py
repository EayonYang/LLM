

# 这个文档主要实现agent主函数定义【模型+上下文memory+environment工具】、运行run

from Model import Model
from Environment import Environment
from Memory import Memory
from Tools import tool_list

model = Model()
memory = Memory()
environment = Environment(tool_list()) # 调用函数，得到工具对象列表。


from ToolAgent import ToolAgent
agent = ToolAgent(model, environment, memory, max_steps=4)

Question = '请调用 multiply 计算 37 乘以 12。'
result = agent.run(Question)
print(result)
