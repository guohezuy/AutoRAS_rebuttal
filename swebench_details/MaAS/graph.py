import torch
import importlib.util
from pathlib import Path

import prompt as prompt_custom
from operator_registry import operator_mapping, operator_names
from maas.provider.llm_provider_registry import create_llm_instance
from maas.utils.cost_manager import CostManager

_OPERATOR_PATH = Path(__file__).with_name("operator.py")
_SPEC = importlib.util.spec_from_file_location("_maas_summary_operator", _OPERATOR_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Unable to load local operator module from {_OPERATOR_PATH}")
operator = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(operator)


class Workflow:
    def __init__(
        self,
        name: str,
        llm_config,
        dataset,
        controller: torch.nn.Module,
        operator_embeddings,
    ) -> None:
        self.name = name
        self.dataset = dataset
        self.llm = create_llm_instance(llm_config)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.llm.cost_manager = CostManager()
        self.controller = controller.to(self.device)
        self.operator_embeddings = operator_embeddings.to(self.device)
        self.selection_operator_instances = {
            operator_name: operator_mapping[operator_name](self.llm)
            for operator_name in operator_names
        }
        self.selection_operator_names = operator_names

    async def __call__(self, problem: str):
        log_probs_layers, selected_names_layers = self.controller.forward(
            problem, self.operator_embeddings, self.selection_operator_names
        )

        current_solution = ""
        solutions = []
        sum_log_prob = 0.0
        terminate = False

        bootstrap_result = await self.selection_operator_instances["Generate"](
            input=problem,
            instruction=prompt_custom.PATCH_GENERATE_PROMPT,
        )
        current_solution = bootstrap_result.get("response", "")
        if current_solution:
            solutions.append(current_solution)

        for layer_idx, selected_names in enumerate(selected_names_layers):
            for op_name in selected_names:
                selected_operator = self.selection_operator_instances[op_name]
                new_solution = current_solution

                if op_name == "Generate":
                    result = await selected_operator(
                        input=problem,
                        instruction=prompt_custom.PATCH_GENERATE_PROMPT,
                    )
                    new_solution = result.get("response", "")
                    if new_solution:
                        solutions.append(new_solution)
                elif op_name == "GenerateCoT":
                    result = await selected_operator(
                        input=problem,
                        instruction=prompt_custom.PATCH_GENERATE_COT_PROMPT,
                    )
                    new_solution = result.get("response", "")
                    if new_solution:
                        solutions.append(new_solution)
                elif op_name == "MultiGenerateCoT":
                    result = await selected_operator(
                        input=problem,
                        instruction=prompt_custom.PATCH_GENERATE_COT_PROMPT,
                    )
                    for candidate in result.get("response", []):
                        generated_patch = candidate.get("response", "")
                        if generated_patch:
                            solutions.append(generated_patch)
                            new_solution = generated_patch
                elif op_name == "SelfRefine" and current_solution:
                    result = await selected_operator(problem=problem, solution=current_solution)
                    new_solution = result.get("response", "")
                    if new_solution:
                        solutions.append(new_solution)
                elif op_name == "ScEnsemble" and len(solutions) >= 2:
                    result = await selected_operator(problem=problem, solutions=solutions)
                    new_solution = result.get("response", current_solution)
                    solutions = [new_solution] if new_solution else solutions
                elif op_name == "EarlyStop":
                    terminate = True
                    break

                if new_solution:
                    current_solution = new_solution

            sum_log_prob += log_probs_layers[layer_idx]
            if terminate:
                break

        if len(solutions) >= 2:
            result = await self.selection_operator_instances["ScEnsemble"](
                problem=problem,
                solutions=solutions,
            )
            final_solution = result.get("response", current_solution)
        else:
            final_solution = current_solution

        return final_solution, self.llm.cost_manager.total_cost, sum_log_prob
