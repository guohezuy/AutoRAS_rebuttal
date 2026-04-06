# SWE-bench Design And Case Overview

This folder organizes five methods under the same reference SWE-bench problem:
- `AutoRAS`
- `AFlow`
- `MaAS`
- `AgentPrune`
- `GDesigner`

## Common Reference Problem

All methods here are aligned to the same SWE-bench case:

- `instance_id`: `django__django-14238`
- `repo`: `django/django`
- `base_commit`: `30e123ed351317b7527f632b3b7dc4e81e850449`

Problem summary:

> `DEFAULT_AUTO_FIELD` subclass check fails for subclasses of `BigAutoField` and `SmallAutoField`.


## File Types

Each method directory mainly contains three kinds of artifacts.

### 1. Design Example

This is the method-specific **agentic system design** produced for the common problem.

- For `AutoRAS`, this is the primitive sequence and policy blocks.
- For `MaAS`, this is the selected operator-layer design.
- For `AgentPrune` and `GDesigner`, this is the graph / node-level design configuration.
- For `AFlow`, this is the generated workflow program design.

Files:
- `AutoRAS/design_example.json`
- `AFlow/design_example.py`
- `MaAS/design_example.json`
- `AgentPrune/design_example.json`
- `GDesigner/design_example.json`

**We also provide a visualized collection of all `design_example` artifacts in `overall_design_example.pdf`.**

### 2. Case Log

This is a **worked example of solving the same common problem with that design**.

Each `case.log` shows how the corresponding design is applied to `django__django-14238`, including prompts, intermediate outputs, and final patch behavior.

Files:
- `AutoRAS/case.log`
- `AFlow/case.log`
- `MaAS/case.log`
- `AgentPrune/case.log`
- `GDesigner/case.log`

### 3. Concrete Implementation

These are the **actual code files** that define how the method works on SWE-bench.

They include primitives, operators, prompts, graph logic, profiles, and method-specific SWE-bench runners.

Although we initialize methods such as AFlow with a three-stage pipeline, the resulting implementation does not necessarily remain a three-stage pipeline, since its behavior can evolve continuously throughout the training and optimization process.

## Per-Method Contents

### AutoRAS

- Design: `AutoRAS/design_example.json`
- Case: `AutoRAS/case.log`
- Implementation:
  - `AutoRAS/function_primitive.py`
  - `AutoRAS/safety_primitive.py`

### AFlow

- Design: `AFlow/design_example.py`
- Case: `AFlow/case.log`
- Implementation:
  - `AFlow/operators.py`
  - `AFlow/prompt.py`

### MaAS

- Design: `MaAS/design_example.json`
- Case: `MaAS/case.log`
- Implementation:
  - `MaAS/graph.py`
  - `MaAS/operator.py`

### AgentPrune

- Design: `AgentPrune/design_example.json`
- Case: `AgentPrune/case.log`
- Implementation:
  - `AgentPrune/swebench_patch_agent.py`
  - `AgentPrune/profile.json`

### GDesigner

- Design: `GDesigner/design_example.json`
- Case: `GDesigner/case.log`
- Implementation:
  - `GDesigner/swebench.py`
  - `GDesigner/profile.json`
