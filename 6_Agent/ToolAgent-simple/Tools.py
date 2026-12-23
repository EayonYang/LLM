
from dataclasses import dataclass
from typing import Callable

###### 定义tool类
@dataclass
class Tool:
    name: str
    description: str
    arguments: dict  # 参数的格式说明；具体的 a、b 由模型每次请求时填写。
    function: Callable

    def schema(self):
        return {'type':'function',
                'function':
                    {'name':self.name,
                     'description':self.description,
                     'parameters':self.arguments,
                     }
                }
    def invoke(self, arguments):
        # ** 把 {"a": 37, "b": 12} 展开成 a=37, b=12。
        return self.function(**arguments)


## 定义每一个tool
def multiply(a: float, b: float) -> dict:
    return {"value": a * b}


## 整合所有的tool列表
def tool_list():
    tools = [Tool(name='multiply', description="计算两个数的乘积",
                  arguments={
                      "type": "object",
                      "properties": {
                          "a": {"type": "number"},
                          "b": {"type": "number"},
                      },
                      "required": ["a", "b"],
                  }, function=multiply)]
    return tools
