TECHNICAL_ANALYSIS_PROMPT_1 = """Analyze the following SWE-bench problem statement and extract key technical details that are essential for generating a correct patch. Focus on:

1. Specific function/method names mentioned that need modification
2. Error types or incorrect behavior described
3. Expected correct behavior or requirements
4. Code patterns or structures involved
5. Any constraints or edge cases mentioned

Provide a concise technical summary that will help guide patch generation. Do not generate the patch itself, only extract and summarize the technical requirements.

Problem: """

TECHNICAL_ANALYSIS_PROMPT_2 = """Analyze the following SWE-bench problem from a different perspective. Focus on:

1. The root cause of the issue described
2. What specific code changes would fix this issue
3. Similar patterns in the codebase that might need similar fixes
4. Potential side effects of the fix
5. Test cases that should be considered

Provide a concise analysis that complements the standard technical requirements. Do not generate the patch itself.

Problem: """

PATCH_REVIEW_PROMPT = """Review the generated patch against the original problem statement. Check for:

1. Does the patch modify the correct file(s) mentioned in the problem?
2. Does the patch address the core issue described (error types, incorrect behavior)?
3. Does the patch implement the expected correct behavior?
4. Are there any logical errors or inconsistencies in the patch?
5. Does the patch handle edge cases and constraints mentioned?

If you find issues, describe them clearly. If the patch looks correct, confirm that it addresses all requirements.

Problem: """
