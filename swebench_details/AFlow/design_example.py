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
        self.ensemble = operator.ScEnsemble(self.llm)

    async def __call__(self, problem: str):
        # Step 1: Analyze problem from two different perspectives
        analysis1 = await self.analyze(
            input=problem,
            instruction=prompt_custom.TECHNICAL_ANALYSIS_PROMPT_1
        )
        analysis1_text = analysis1.get("response", "")

        analysis2 = await self.analyze(
            input=problem,
            instruction=prompt_custom.TECHNICAL_ANALYSIS_PROMPT_2
        )
        analysis2_text = analysis2.get("response", "")

        # Step 2: Generate two candidate patches with different contexts
        candidates = []

        enhanced_input1 = f"Problem: {problem}\n\nTechnical Analysis: {analysis1_text}"
        result1 = await self.generate(input=enhanced_input1)
        answer1 = result1.get("answer") or result1.get("response") or ""
        candidates.append(answer1)

        enhanced_input2 = f"Problem: {problem}\n\nTechnical Analysis: {analysis2_text}"
        result2 = await self.generate(input=enhanced_input2)
        answer2 = result2.get("answer") or result2.get("response") or ""
        candidates.append(answer2)

        # Step 3: Use ensemble to select the best patch
        ensemble_result = await self.ensemble(
            solutions=candidates,
            problem=problem
        )
        selected_patch = ensemble_result.get("response", "")

        # Step 4: Review the selected patch
        review_input = f"Problem: {problem}\n\nSelected Patch: {selected_patch}"
        review_result = await self.review(
            input=review_input,
            instruction=prompt_custom.PATCH_REVIEW_PROMPT
        )
        review_text = review_result.get("response", "")

        # Step 5: Regenerate if review still finds issues
        if "issue" in review_text.lower() or "incorrect" in review_text.lower():
            revised_input = f"Problem: {problem}\n\nSelected Patch: {selected_patch}\n\nReview Feedback: {review_text}"
            revised_result = await self.generate(input=revised_input)
            final_answer = revised_result.get("answer") or revised_result.get("response") or ""
        else:
            final_answer = selected_patch

        return final_answer, self.llm.get_usage_summary()["total_cost"]
