TECHNICAL_ANALYSIS_PROMPT = """Analyze the following SWE-bench problem statement and extract key technical details that are essential for generating a correct patch. Focus on:

1. Specific function/method names mentioned that need modification
2. Error types or incorrect behavior described
3. Expected correct behavior or requirements
4. Code patterns or structures involved
5. Any constraints or edge cases mentioned

Provide a concise technical summary that will help guide patch generation. Do not generate the patch itself, only extract and summarize the technical requirements.

Problem: {input}"""

PATCH_REVIEW_PROMPT = """Review the generated patch against the original problem statement and technical requirements. Check for:

1. Does the patch modify the correct file(s) mentioned in the problem?
2. Does the patch address the core issue described (error types, incorrect behavior)?
3. Does the patch implement the expected correct behavior?
4. Are there any logical errors or inconsistencies in the patch?
5. Does the patch handle edge cases and constraints mentioned?

If you find issues, describe them clearly. If the patch looks correct, confirm that it addresses all requirements.

Problem: {input}"""

ANSWER_GENERATION_PROMPT = """
Think step by step and solve the problem.
1. In the "thought" field, explain your thinking process in detail.
2. In the "answer" field, provide the final answer concisely and clearly. The answer should be a direct response to the question, without including explanations or reasoning.
Your task: {input}
"""
