from typing import Literal
import operators as operator
import prompt as prompt_custom
from scripts.async_llm import create_llm_instance


from scripts.evaluator import DatasetType

class Workflow:
    def __init__(
        self,
        name: str,
        llm_config,
        dataset: DatasetType,
    ) -> None:
        self.name = name
        self.dataset = dataset
        self.llm = create_llm_instance(llm_config)
        self.analyze = operator.Custom(self.llm)
        self.generate = operator.AnswerGenerate(self.llm)
        self.review = operator.Custom(self.llm)

    async def __call__(self, problem: str):
        # Step 1: Analyze problem to extract technical context
        analysis = await self.analyze(
            input=problem,
            instruction=prompt_custom.TECHNICAL_ANALYSIS_PROMPT
        )
        analysis_text = analysis.get("response", "")
        
        # Step 2: Generate patch with enhanced context
        enhanced_input = f"Problem: {problem}\n\nTechnical Analysis: {analysis_text}"
        result = await self.generate(input=enhanced_input)
        answer = result.get("answer") or result.get("response") or ""
        
        # Step 3: Review the generated patch against requirements
        review_input = f"Problem: {problem}\n\nTechnical Requirements: {analysis_text}\n\nGenerated Patch: {answer}"
        review_result = await self.review(
            input=review_input,
            instruction=prompt_custom.PATCH_REVIEW_PROMPT
        )
        review_text = review_result.get("response", "")
        
        # If review suggests issues, incorporate feedback
        if "issue" in review_text.lower() or "incorrect" in review_text.lower():
            # Generate revised patch with review feedback
            revised_input = f"Problem: {problem}\n\nTechnical Analysis: {analysis_text}\n\nInitial Patch: {answer}\n\nReview Feedback: {review_text}"
            revised_result = await self.generate(input=revised_input)
            answer = revised_result.get("answer") or revised_result.get("response") or ""
        
        return answer, self.llm.get_usage_summary()["total_cost"]
