from prompt import ANSWER_GENERATION_PROMPT


class Operator:
    def __init__(self, llm, name: str):
        self.llm = llm
        self.name = name


class Custom(Operator):
    def __init__(self, llm, name: str = "Custom"):
        super().__init__(llm, name)

    async def __call__(self, input, instruction):
        prompt = instruction + input
        response = await self.llm(prompt)
        return {"response": response}


class AnswerGenerate(Operator):
    def __init__(self, llm, name: str = "AnswerGenerate"):
        super().__init__(llm, name)

    async def __call__(self, input: str):
        prompt = ANSWER_GENERATION_PROMPT.format(input=input)
        response = await self.llm(prompt)
        return {"response": response, "answer": response}
