import warnings
import os
import json
import re
import torch

warnings.filterwarnings("ignore")
from transformers import AutoModelForCausalLM, AutoTokenizer
from generate import block_diffusion_generate
from vllm import LLM, SamplingParams


def extract_slots_with_prefix(text):
    # 匹配：
    # s<number>: <content>    （content 可以跨多行，直到下一个 sX: 或文本结束）
    pattern = r"(s\d+:\s*.*?)(?=\ns\d+:|$)"
    
    matches = re.findall(pattern, text, flags=re.S)
    slots = [m.strip() for m in matches]
    return slots


def build_nar_think_prompt(problem: str, k: int = 3, code_task: bool = False) -> str:

    """
    Build prompt for the NAR model to generate hidden reasoning (THINK).NAR model should only output reasoning slots, not the final answer.
    The model must output K reasoning slots (multi-perspective), not a single causal chain.
    """
    # 自动生成 s1: ... s2: ... ... sK: ...

    slot_format = "\n".join([f"s{i}: ..." for i in range(1, k + 1)])
    common_instruction = (
            f"Task: Generate {k} independent reasoning fragments (slots) about this problem simultaneously.\n"
            f"Problem: {problem}\n\n"
            "Requirements:\n"
            "1. **Independence**: The slots must NOT form a linear step-by-step solution. Slot 2 should NOT depend on the output of Slot 1.\n"
            "2. **Abstractness**: Each slot should capture a high-level idea, insight, or approach relevant to solving the problem, without going into full solution details.\n"
            "3. **Diversity**: Each slot should focus on a distinct aspect. For example:\n"
            "   - s1: Analyze key constraints or definitions.\n"
            "   - s2: Identify potential edge cases, estimates, or underlying principles.\n"
            "   - s3: Brainstorm a specific method or theorem that applies (without solving it fully).\n"
            "4. **Format**: Strictly follow the s1, s2... format. Don't include any additional text or explanation.\n"
            f"Format output as:\n{slot_format}\n"
        )

    if code_task:
        constraint = "DO NOT output any code implementation."
    else:
        constraint = "DO NOT output the final solution steps or answer."

    return (
        common_instruction +
        f"Respond ONLY with reasoning slots started with s1, s2, ... {constraint}\n"
    )
    
    
math_data_path = "/opt/tiger/sahara/git/NAR_AR/data/MATH_train.json"

with open(math_data_path, "r") as f:
    math_data = json.load(f)
    
question = math_data[15]['question']
# question = "Given an array of integers, find the 'majority element'. The majority element is defined as the element that appears more than $\lfloor n / 2 \rfloor$ times. Assume the array is non-empty and the majority element always exists."


prompt = build_nar_think_prompt(question, k=3, code_task=False)
print(prompt)





os.environ["CUDA_VISIBLE_DEVICES"] = "3"




model_id = "/opt/tiger/sahara/models/ThinkPRM-14B" # Replace with actual model ID on Hub
tokenizer = AutoTokenizer.from_pretrained(model_id)
llm = LLM(model=model_id, max_model_len=16384, enforce_eager=True, task="score")

# Example problem and solution
problem = question
prefix = '''s1: The problem requires finding a point equidistant from four given points in 3D space, which implies the point lies at the intersection of the perpendicular bisecting planes of segments connecting these points.  
s2: The condition AP = BP = CP = DP suggests that P is the center of a sphere passing through all four points, meaning the four points are concyclic (cospherical) and P is its center.  
s3: The symmetry of the coordinates—where each point lies on a different axis—indicates that the solution P may have a position of the form (x, y, z) with magnitudes related to the reciprocal scaling of the input points.'''


k = 3


def prm_score_slots(slots, problem, llm):
    scored = {}

    for i, slot in enumerate(slots, 1):
        text_1 = f"""You are evaluating a reasoning fragment for the following problem.

[Problem]
{problem}

Determine whether the reasoning fragment is logically valid and helpful.
"""

        text_2 = slot   # ★ 只放 reasoning fragment 本身

        score = llm.score(text_1, text_2)
        scored[f"s{i}"] = {
            "slot": slot,
            "score": float(score),
        }

    return scored


slots = extract_slots_with_prefix(prefix)

scores = prm_score_slots(slots, problem, llm)
print(scores)
