"""
Trado RL Rollout Script with NAR→AR Architecture

Architecture:
    Two-stage generation for high-quality reasoning and answers:
    
    Stage A: NAR Model (Non-Auto-Regressive, Trainable)
        - Input: Question
        - Output: Hidden reasoning (THINK) wrapped in <think>...</think>
        - Purpose: Generate high-quality, step-by-step reasoning
        - Training: YES gradient, optimized via RL
    
    Stage B: AR Model (Auto-Regressive, Frozen)
        - Input: Question + NAR's THINK
        - Output: Final answer in \boxed{}
        - Purpose: Generate precise final answer based on reasoning
        - Training: NO gradient, parameters frozen
    
    Data Flow:
        question → NAR(trainable) → think → AR(frozen) → answer → reward
                                  ↑                          ↓
                              (optimized)                (no grad)
Key Design:
    - Only NAR model is optimized during training
    - AR provides consistent, high-quality reasoning guidance
    - Final answers for reward calculation come from AR
    - Clean separation between reasoning and answer generation
"""

import os as _os
_os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")




# Consolidate all caches into the local high-speed disk (NVMe or /dev/shm)
# Local high-speed cache (NVMe or /dev/shm)
# _cache_root = "/dev/shm/torch_cache"       # or "/local_nvme/torch_cache"
# _os.makedirs(_cache_root, exist_ok=True)
# _os.environ["TORCH_EXTENSIONS_DIR"] = _os.path.join(_cache_root, "torch_extensions")
# _os.environ["TRITON_CACHE_DIR"]      = _os.path.join(_cache_root, "triton")
# _os.environ["XDG_CACHE_HOME"]        = _cache_root
# _os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")



# _os.environ.setdefault("TORCH_NCCL_BLOCKING_WAIT", "1")
# _os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
# _os.environ.pop("NCCL_BLOCKING_WAIT", None)
# _os.environ.pop("NCCL_ASYNC_ERROR_HANDLING", None)

import os
import gc
import re
import json
import socket
import torch, math
import gc
from termcolor import cprint
import random
import torch.multiprocessing as mp
from jinja2 import Template
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams
from omegaconf import DictConfig, ListConfig, OmegaConf
from jetengine_ext.llm import LLM as JetLLM
from jetengine_ext.sampling_params import SamplingParams as JetSamplingParams


def get_config():
    cli_conf = OmegaConf.from_cli()
    yaml_conf = OmegaConf.load(cli_conf.config)
    conf = OmegaConf.merge(yaml_conf, cli_conf)
    return conf

# obtain prompt (original single-model prompt, kept for code tasks)
def get_prompt(data_i):
    return Template(system_prompts).render(problem = data_i["question"])

def shutdown_vllm(llm_obj):
    try:
        # 常见：llm_obj.llm_engine.shutdown()
        if hasattr(llm_obj, "llm_engine") and hasattr(llm_obj.llm_engine, "shutdown"):
            llm_obj.llm_engine.shutdown()
        # 有些版本：llm_obj.engine.shutdown()
        elif hasattr(llm_obj, "engine") and hasattr(llm_obj.engine, "shutdown"):
            llm_obj.engine.shutdown()
    except Exception as e:
        print(f"[WARN] vLLM shutdown failed: {e}")
    finally:
        del llm_obj
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()



# ==================== NAR→AR Prompt Functions ====================

def build_nar_think_prompt(problem: str, k: int = 3, code_task: bool = False) -> str:
    """
    Build prompt for the NAR model to generate hidden reasoning (THINK).
    NAR model should only output reasoning slots, not the final answer.
    
    The model must output K reasoning slots (multi-perspective),
    not a single causal chain.
    """
    # 自动生成 s1: ... s2: ... ... sK: ...
    slot_format = "\n".join([f"s{i}: ..." for i in range(1, k + 1)])

    common_instruction = (
        f"{problem}\n"
        f"You should generate {k} reasoning slots/nodes about this problem.\n"
        "These slots are NOT a single causal sequence, but multiple reasoning fragments "
        "from different perspectives around the same question.\n"
        "Format your hidden reasoning as:\n"
        f"{slot_format}\n"
    )

    # Code-task specialization
    if code_task:
        constraint = "DO NOT output any code."
    else:
        constraint = "DO NOT output the final answer."

    return (
        "<|im_start|>user\n"
        + common_instruction +
        f"Respond ONLY with your hidden reasoning slots wrapped in <think>...</think>. {constraint}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n"
    )



def build_ar_answer_prompt(problem: str, think: str, code_task: bool = False, test_method: str = "function") -> str:
    """
    Build prompt for the AR model to generate the final answer.
    Inject NAR's reasoning and ask for only the final answer.
    
    For code tasks: output code in ```python ``` block
    For math tasks: output answer in \boxed{}
    """
    if code_task:
        if test_method == "stdio":
            return (
                "<|im_start|>user\n"
                f"Problem:\n{problem}\n\n"
                "Here is expert reasoning to guide you:\n"
                f"<think>\n{think}\n</think>\n\n"
                "Now provide ONLY the code inside ```python ```. Use input() to read input and print() to produce output in your script. Do not repeat the reasoning.\n"
                "<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
        else:  # function
            return (
                "<|im_start|>user\n"
                f"Problem:\n{problem}\n\n"
                "Here is expert reasoning to guide you:\n"
                f"<think>\n{think}\n</think>\n\n"
                "Now provide ONLY the code inside a single Python code block ```python ```. Do not include more than one code block. Do not repeat the reasoning.\n"
                "<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
    else:  # math task
        return (
            "<|im_start|>user\n"
            f"Problem:\n{problem}\n\n"
            "Here is expert reasoning to guide you:\n"
            f"<think>\n{think}\n</think>\n\n"
            "Now provide ONLY the final answer inside \\boxed{{}}. Do not repeat the reasoning.\n"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
        )


# ==================== Prm Verification Functions ====================


        # ---------------- helpers ----------------
def extract_slots_with_prefix(text: str):
    """
    提取形如:
    s1: ...
    s2: ...
    的段落（跨行），并保留 "sX:" 前缀。
    """
    if not text:
        return []
    pattern = r"(s\d+:\s*.*?)(?=\n\s*s\d+:\s*|$)"
    matches = re.findall(pattern, text, flags=re.S | re.I)
    return [m.strip() for m in matches]

def extract_prm_verdicts(verification_cot: str) -> dict:
    """
    从 PRM 格式的 verification cot 中提取 slot 对应的 verdicts。

    Args:
        verification_cot (str): PRM 格式的 verification cot，包含多个 slot 的内容。

    Returns:
        dict: 一个字典，键为 slot 编号（如 "s1"），值为该 slot 对应的 verdict（"correct" 或 "incorrect"）。
        {'s1': 'correct', 's2': 'correct', 's3': 'incorrect'}
    """

    if not verification_cot:
        return {}

    slot_pattern = re.compile(
        r"\*\*Slot\s+(s\d+):\*\*(.*?)(?=\*\*Slot\s+s\d+:\*\*|\Z)",
        re.DOTALL | re.IGNORECASE
    )
    verdict_pattern = re.compile(r"\\boxed\{(correct|incorrect)\}", re.IGNORECASE)

    verdicts = {}
    for slot, content in slot_pattern.findall(verification_cot):
        m = verdict_pattern.search(content)
        verdicts[slot.lower()] = m.group(1).lower() if m else "unknown"
    return verdicts

def build_verified_think(original_think: str, verification_cot: str, keep_unknown: bool = False) -> str:
    """
    用 PRM verdict 过滤 original_think 里的 slots，拼回一个字符串。
    - keep_unknown=False: 只保留 correct
    - keep_unknown=True: correct + unknown 都保留
    """
    slots = extract_slots_with_prefix(original_think)  # ["s1: ...", "s2: ..."]
    verdicts = extract_prm_verdicts(verification_cot)  # {"s1": "correct", ...}

    kept = []
    for slot_text in slots:
        # slot_id: "s1"
        m = re.match(r"\s*(s\d+)\s*:", slot_text, flags=re.I)
        if not m:
            continue
        slot_id = m.group(1).lower()
        v = verdicts.get(slot_id, "unknown")

        if v == "correct" or (keep_unknown and v == "unknown"):
            kept.append(slot_text)

    # 兜底：如果全被过滤，至少返回空串（或者你也可以返回 original_think）
    return "\n".join(kept).strip()

def build_prm_verify_prompt(slots, problem, k=3):
    """
    Build prompt for the ThinkPRM-14B model to verify reasoning slots.
    code task need to be implemented later
    """
    prompt = f"""You are given a math problem and {k} independent reasoning fragments (slots) about this problem:

    [Math Problem]

    {problem}

    [Solutions]

    {slots}

    Review and critique each step in the proposed solutions to determine whether each step is correct. If the solution is incomplete, only verify the provided steps.
    """

    return prompt


# ==================================================================


def extract_final_boxed_answer(s: str):
    tag = r'\boxed{'
    start = s.rfind(tag)          # last \boxed{
    if start == -1:
        return "Can not extract the answer!"

    i = start + len(tag)
    depth = 1                    # we are already inside one '{'
    buf = []

    while i < len(s) and depth:
        ch = s[i]
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:       # matching '}' for the opening \boxed{
                break
        buf.append(ch)
        i += 1

    return ''.join(buf) if depth == 0 else "Can not extract the answer!"




def extract_code(full_output):
    matches = re.findall(r"```python(.*?)```", full_output, re.DOTALL)
    if matches:
        code_output = matches[-1].strip()
    else:
        code_output = "We can not extract the code in the output. "
    return code_output


def get_data_chunk(data, num_node, node_idx):
    total = len(data)
    chunk_size = (total + num_node - 1) // num_node 
    start_idx = node_idx * chunk_size
    end_idx = min((node_idx + 1) * chunk_size, total)
    return data[start_idx:end_idx]




def _patch_safe_destroy():
    import torch.distributed as dist
    _real_destroy = dist.destroy_process_group
    def _safe_destroy(group=None):
        try:
            if not dist.is_available():
                return
            try:
                if not dist.is_initialized():
                    return
            except Exception:
                return
            _real_destroy(group)
        except AssertionError:
            pass
    dist.destroy_process_group = _safe_destroy



def _llm_worker_run(args):
    (model_path, tp, block_size, sampling_kwargs, vis_ids,
     prompts_slice, indices_slice, enforce_eager, max_active, store_port) = args

    import os
    # 1) Setup environment (critical for correct worker behavior)
    os.environ.setdefault("TORCH_NCCL_BLOCKING_WAIT", "1")
    os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
    os.environ.pop("NCCL_BLOCKING_WAIT", None)
    os.environ.pop("NCCL_ASYNC_ERROR_HANDLING", None)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, vis_ids))
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(store_port)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    # 1.1) Create a per-worker `sitecustomize.py` and inject it into PYTHONPATH 
    patch_dir = f"/tmp/je_site_{store_port}"
    os.makedirs(patch_dir, exist_ok=True)
    patch_file = os.path.join(patch_dir, "sitecustomize.py")
    with open(patch_file, "w") as _f:
        _f.write(
            "import os\n"
            "import torch.distributed as dist\n"
            "_real = dist.init_process_group\n"
            "def _wrapped(backend, init_method=None, *args, **kwargs):\n"
            "    port = os.environ.get('JE_TCP_PORT')\n"
            "    if port and isinstance(init_method, str) and init_method.startswith('tcp://localhost:2333'):\n"
            "        init_method = f'tcp://127.0.0.1:{port}'\n"
            "    return _real(backend, init_method, *args, **kwargs)\n"
            "dist.init_process_group = _wrapped\n"
        )
    os.environ["PYTHONPATH"] = patch_dir + (":" + os.environ["PYTHONPATH"] if "PYTHONPATH" in os.environ else "")
    os.environ["JE_TCP_PORT"] = str(store_port)

    # 2) Import torch and patch the current worker process
    import torch
    import torch.distributed as dist
    _patch_dist_port(store_port)
    _patch_safe_destroy()
    torch.cuda.set_device(0)

    print(f"[worker pid={os.getpid()}] CVD={os.environ['CUDA_VISIBLE_DEVICES']}, port={store_port}, prompts={len(prompts_slice)}", flush=True)

    # 3) Import jetengine and create the engine
    from jetengine_ext.llm import LLM
    from jetengine_ext.sampling_params import SamplingParams

    llm = LLM(
        model_path,
        enforce_eager=enforce_eager,
        tensor_parallel_size=tp,
        mask_token_id=151669,
        block_length=block_size
    )
    sp = SamplingParams(**sampling_kwargs)
    outs = llm.generate_streaming(prompts_slice, sp, max_active=max_active)
    
    triples = []
    for j, o in enumerate(outs):
        triples.append((
            indices_slice[j],
            o["text"],
            o.get("first_unmask_times", None)
        ))

    try:
        if hasattr(llm, "shutdown"):
            llm.shutdown()
    except Exception:
        pass

    return triples



def _llm_worker_entry(args, out_q):
    import traceback, os
    try:
        res = _llm_worker_run(args)
        out_q.put(("ok", res))
    except Exception:
        out_q.put(("err", {
            "pid": os.getpid(),
            "port": args[-1],
            "traceback": traceback.format_exc(),
        }))


def _find_free_port():
    s = socket.socket(); s.bind(('', 0))
    p = s.getsockname()[1]; s.close()
    return p

def _patch_dist_port(port: int):
    import torch.distributed as _dist
    _real_init = _dist.init_process_group

    def _wrapped(backend, init_method=None, *args, **kwargs):
        if isinstance(init_method, str) and init_method.startswith("tcp://localhost:2333"):
            init_method = f"tcp://127.0.0.1:{port}"
        return _real_init(backend, init_method, *args, **kwargs)

    _dist.init_process_group = _wrapped



def random_select(data_list, random_k):
    data_list = random.sample(data_list, random_k)
    return data_list

if __name__ == "__main__":



    tp = int(get_config().rollout.tensor_parallel_size)

    if tp == 1:
        os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
        os.environ.setdefault("TORCH_NCCL_BLOCKING_WAIT", "1")
        os.environ.setdefault("NCCL_P2P_DISABLE", "1")
        os.environ.setdefault("NCCL_IB_DISABLE", "1")
    else:
        for k in [
            "NCCL_P2P_DISABLE", "NCCL_IB_DISABLE",
            "TORCH_NCCL_BLOCKING_WAIT", "TORCH_NCCL_ASYNC_ERROR_HANDLING",
            "NCCL_BLOCKING_WAIT", "NCCL_ASYNC_ERROR_HANDLING",
        ]:
            os.environ.pop(k, None)



    from transformers import AutoModelForCausalLM, AutoTokenizer

    import os, sys, atexit, signal, torch.distributed as dist


    def _set_arch():
        try:
            if torch.cuda.is_available():
                major, minor = torch.cuda.get_device_capability(0)
                os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        except Exception:
            pass
    _set_arch()

    

    if "MASTER_PORT" not in os.environ:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(_find_free_port())

    _llm = None
    _child_ps = []

    def _cleanup():
        global _llm
        try:
            if _llm is not None and hasattr(_llm, "shutdown"):
                _llm.shutdown()
        except Exception:
            pass
        for p in _child_ps:
            try:
                if hasattr(p, "terminate"): p.terminate()
            except Exception:
                pass
        for p in _child_ps:
            try:
                if hasattr(p, "join"): p.join(timeout=2)
            except Exception:
                pass

    atexit.register(_cleanup)
    def _sig_handler(sig, frame):
        _cleanup()
        sys.exit(130 if sig == signal.SIGINT else 143)

    signal.signal(signal.SIGINT,  _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)



    config = get_config()

    try:
        if mp.get_start_method(allow_none=True) != "spawn":
            mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    
    
    system_prompts = '''<|im_start|>user\n{{problem}}\nPlease reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n<|im_start|>assistant\n'''
    if config.rollout.start_with_think:
        system_prompts = '''<|im_start|>user\nYou need to put your final answer in \\boxed{}. This is the problem:\n{{problem}}<|im_end|>\n<|im_start|>assistant<think>\n'''


    project_name = config.experiment.project

    if config.experiment.current_epoch == 1:
        pretrained_model = config.model.pretrained_model
    else:
        pretrained_model = "../" + project_name + "/ckpt/" + config.model.optimized_name

    code_task = False
    if config.experiment.function == "train":
        dataset = config.dataset.train_dataset
        k_sample = config.rollout.num_response_per_task

        if config.dataset.data_type == "code":
            code_task = True
            system_prompts_function = '''<|im_start|>user\n{{problem}}\nPlace your code within a single Python code block ```python ```. Do not include more than one code block. <|im_end|>\n<|im_start|>assistant\n'''
            system_prompts_stdio = '''<|im_start|>user\nThis is the problem:\n{{problem}}\nYou should put your code in ```python ```. Use input() to read input and print() to produce output in your script. <|im_end|>\n<|im_start|>assistant\n'''
            if config.rollout.start_with_think:
                system_prompts_stdio = '''<|im_start|>user\nThis is the problem:\n{{problem}}\nYou should put your code in ```python ```. Use input() to read input and print() to produce output in your script. <|im_end|>\n<|im_start|>assistant<think>\n'''

        outputs_name = "rl-" + pretrained_model.replace("/", ".") + "-" + dataset
        
    elif config.experiment.function == "evaluation":
        dataset = config.evaluation.eval_dataset
        if config.evaluation.data_type == "code":
            code_task = True
            system_prompts_function = '''<|im_start|>user\n{{problem}}\nPlace your code within a single Python code block ```python ```. Do not include more than one code block. <|im_end|>\n<|im_start|>assistant\n'''
            system_prompts_stdio = '''<|im_start|>user\nThis is the problem:\n{{problem}}\nYou should put your code in ```python ```. Use input() to read input and print() to produce output in your script. <|im_end|>\n<|im_start|>assistant\n'''
            if config.rollout.start_with_think:
                system_prompts_stdio = '''<|im_start|>user\nThis is the problem:\n{{problem}}\nYou should put your code in ```python ```. Use input() to read input and print() to produce output in your script. <|im_end|>\n<|im_start|>assistant<think>\n'''

        k_sample = config.evaluation.num_response_per_task

        config.rollout.tensor_parallel_size = config.evaluation.tensor_parallel_size
        config.rollout.max_active = config.evaluation.max_active
        config.rollout.max_token = config.evaluation.max_token
        config.rollout.remasking_strategy = config.evaluation.remasking_strategy
        config.rollout.dynamic_threshold = config.evaluation.dynamic_threshold
        config.rollout.denoising_steps_per_block = config.evaluation.denoising_steps_per_block
        config.rollout.temperature = config.evaluation.temperature
        config.rollout.top_p = config.evaluation.top_p
        config.rollout.top_k = config.evaluation.top_k
        config.rollout.block_size = config.evaluation.block_size

        outputs_name = "eval-" + pretrained_model.replace("/", ".") + "-" + dataset
    

    

    with open("../data/" + dataset + ".json", 'r') as f:
        data = json.load(f)

    num_node = config.experiment.num_node
    node_index = config.experiment.node_index
    if num_node > 1:
        if config.experiment.function == "train":
            random.shuffle(data)
        data = get_data_chunk(data, num_node, node_index)


    if config.experiment.function == "train":
        random_select_num = config.rollout.num_task_per_step
        random_select_num = int(random_select_num / num_node)
        random_select_num = min(random_select_num, len(data))
        data = random_select(data, random_select_num)
    
    # ==================== Data Sampling Control ====================
    # Allow further sampling for AR-NAR testing (e.g., use only 10% of data)
    if hasattr(config.rollout, "data_sample_ratio"):
        sample_ratio = float(config.rollout.data_sample_ratio)
        if 0 < sample_ratio < 1.0:
            sample_size = max(1, int(len(data) * sample_ratio))
            data = random_select(data, sample_size)
            cprint(f"🎯 Using {sample_ratio*100:.0f}% of data ({sample_size}/{len(data)} tasks) for NAR→AR generation", "yellow", attrs=["bold"])
    
    num = len(data)

    # ==================== Model Paths ====================
    # Get AR and NAR model paths from config
    ar_model_path = os.path.expanduser(
        getattr(config.model, "ar_model_path", pretrained_model)
    )
    nar_model_path = os.path.expanduser(
        getattr(config.model, "nar_model_path", pretrained_model)
    )

    prm_path = os.path.expanduser(
        getattr(config.model, "prm_path", pretrained_model)
    )

    
    # Load tokenizers early
    nar_tokenizer = AutoTokenizer.from_pretrained(nar_model_path, trust_remote_code=True)
    ar_tokenizer = None
    
    block_size = config.rollout.block_size
    

    # ==================== Check if NAR→AR mode is enabled ====================
    use_ar_nar = hasattr(config.model, "ar_model_path") and hasattr(config.model, "nar_model_path")
    
    if use_ar_nar:
        cprint("=" * 80, "cyan")
        cprint("NAR→AR Architecture Enabled", "cyan", attrs=["bold"])
        cprint(f"AR Model:  {ar_model_path}", "cyan")
        cprint(f"NAR Model: {nar_model_path}", "cyan")
        cprint("=" * 80, "cyan")
    else:
        cprint("Using traditional single-model generation", "yellow")


    # initialization
    generation_prompts = []
    prefix_list = []
    index_list = []
    restored_outputs = []
    restored_steps = []
    training_outputs = []
    training_steps = []
    tokenizer_for_length = nar_tokenizer
    for i in range(num):
        # preprocess
        if code_task:
            if data[i]["test_method"] == "stdio":
                system_prompts = system_prompts_stdio
                prefix_list = prefix_list + [None] * k_sample
            else:
                system_prompts = system_prompts_function + data[i]["prefix"]
                prefix_list = prefix_list + [data[i]["prefix"]] * k_sample
        generation_prompts = generation_prompts + [get_prompt(data[i])] * k_sample
        
        index_list = index_list + [i] * k_sample
        data[i]["full_output"] = []
        data[i]["step_map"] = []
        data[i]["extracted_output"] = []
        data[i]["response_length"] = []
        data[i]["prompt"] = get_prompt(data[i])
        
        # Initialize AR-NAR specific fields
        if use_ar_nar:
            data[i]["nar_thinks"] = []
            data[i]["prm_verified_thinks"] = []
            data[i]["ar_answers"] = []
    


    # ==================== Generation Logic ====================
    
    if use_ar_nar:
        # ========== NAR→PRM→AR Three-Stage Generation ==========
        # from jetengine_ext.llm import LLM
        # from jetengine_ext.sampling_params import SamplingParams
        
        cprint("=" * 80, "green")
        cprint("Starting NAR→PRM→AR Three-Stage Generation", "green", attrs=["bold"])
        cprint("=" * 80, "green")
        
        # ----------------- Stage A: NAR generates THINK -----------------
        cprint("\n[Stage A] NAR Model: Generating Reasoning (THINK)...", "cyan", attrs=["bold"])
        
        nar_prompts = []
        task_indices = []  # Track which task each prompt belongs to
        for i in range(num):
            for _ in range(k_sample):
                # For code tasks with function test method, prepend prefix to question
                question = data[i]["question"]
                if code_task and data[i].get("test_method") == "function" and "prefix" in data[i]:
                    question = data[i]["prefix"] + question
                
                nar_prompts.append(build_nar_think_prompt(question, k=3, code_task=code_task))
                task_indices.append(i)
        
        # NAR sampling parameters (trainable model)
        nar_sp = JetSamplingParams(
            temperature=float(config.rollout.temperature),
            topk=int(config.rollout.top_k),
            topp=float(config.rollout.top_p),
            max_tokens=int(config.rollout.max_token),
            remasking_strategy=config.rollout.remasking_strategy,
            block_length=block_size,
            denoising_steps=int(config.rollout.denoising_steps_per_block),
            dynamic_threshold=float(config.rollout.dynamic_threshold)
        )
        
        nar_tp = int(config.rollout.tensor_parallel_size)
        nar_max_active = int(config.rollout.max_active)
        
        # Create NAR engine
        nar_llm = JetLLM(
            nar_model_path,
            enforce_eager=(nar_tp == 1),
            tensor_parallel_size=nar_tp,
            mask_token_id=151669,
            block_length=block_size
        )
        
        # Generate THINK with NAR
        nar_outputs = nar_llm.generate_streaming(nar_prompts, nar_sp, max_active=nar_max_active)
        
        nar_thinks_raw = []
        nar_step_maps = []
        for o in nar_outputs:
            nar_thinks_raw.append(o["text"])
            nar_step_maps.append(o.get("first_unmask_times", []))
        
        # Cleanup NAR engine
        try:
            if hasattr(nar_llm, "shutdown"):
                nar_llm.shutdown()
        except Exception:
            pass
        
        # Extract THINK content for AR prompt
        cleaned_thinks = []
        pattern = re.compile(r"<think>(.*?)</think>", re.DOTALL)
        for text in nar_thinks_raw:
            match = pattern.search(text)
            if match:
                cleaned_thinks.append(match.group(1).strip())
            else:
                cleaned_thinks.append(text.strip())
        
        cprint(f"✓ Generated {len(nar_thinks_raw)} THINK outputs from NAR model", "green")



        # ----------------- Stage B: PRM verify THINK -----------------
        use_prm = config.prm.verify
        if use_prm:

            cprint("\n[Stage B] PRM Model: Verifying Reasoning (THINK)...", "cyan", attrs=["bold"])
            prm_prompts = []
            for j, i_task in enumerate(task_indices):
                prm_prompts.append(
                    build_prm_verify_prompt(cleaned_thinks[j], data[i_task]["question"])
                )

            ## ========== Use vllm for PRM verification (frozen model) ========== 

            prm_tokenizer = AutoTokenizer.from_pretrained(prm_path)
            prm = LLM(model=prm_path, max_model_len=2048, enforce_eager=True, tensor_parallel_size=tp)  # 你需要的话也可加 enforce_eager=True

            prm_sp = SamplingParams(
                temperature=0.0,
                max_tokens=4096,
                stop=None
            )

            # 把 prm_prompts 包成 PRM 的 chat template
            chat_prompts = []
            for p in prm_prompts:
                chat_prompts.append(
                    prm_tokenizer.apply_chat_template(
                        [{"role": "user", "content": p}],
                        tokenize=False,
                        add_generation_prompt=True
                    ) + "Let's verify slot by slot:"
                )

            # vLLM 批量生成
            prm_outputs = []
            prm_batch_size = 8
            cprint(f"Generating {len(prm_prompts)} VERIFIED THINK outputs in batches of {prm_batch_size}...", "cyan")

            for st in range(0, len(chat_prompts), prm_batch_size):
                batch = chat_prompts[st: st + prm_batch_size]
                out = prm.generate(batch, prm_sp)   # 顺序与 batch 输入一致
                prm_outputs.extend(out)

            # 保险：确保一一对应（如果不等，直接 raise，避免 silent bug）
            if len(prm_outputs) != len(chat_prompts):
                raise RuntimeError(f"vLLM outputs mismatch: {len(prm_outputs)} vs {len(chat_prompts)}")

            # 每条生成一个 verified think 字符串
            prm_verified_thinks = []
            for j in range(len(prm_outputs)):
                verification_cot = prm_outputs[j].outputs[0].text if prm_outputs[j].outputs else ""
                try:
                    verified = build_verified_think(
                        original_think=cleaned_thinks[j],
                        verification_cot=verification_cot,
                        keep_unknown=False  # 只保留 correct；如果你想 unknown 也保留改成 True
                    )
                except Exception:
                    # 兜底：解析炸了也要保证长度对齐
                    verified = ""  # 或者 verified = cleaned_thinks[j]
                prm_verified_thinks.append(verified)

            # 1) 先关 vLLM engine（关键）
            try:
                shutdown_vllm(prm)
            except Exception as e:
                print(f"[WARN] shutdown failed: {e}")


            assert len(prm_verified_thinks) == len(prm_prompts)
        
        else:
            cprint("\n[Stage B] PRM Model: Skip Verifying Reasoning (THINK)...", "cyan", attrs=["bold"])
            prm_verified_thinks = cleaned_thinks


  
        # ----------------- Stage C: AR generates ANSWER -----------------

        cprint("\n[Stage C] AR Model: Generating Answers (based on THINK)...", "cyan", attrs=["bold"])
        
        ## Get AR rollout config (fallback to regular rollout if not specified)
        ar_config = getattr(config, "ar_rollout", config.rollout)
        
        
        ## Build AR prompts with NAR's thinking
        ar_prompts = []
        for j, i_task in enumerate(task_indices):
            test_method = data[i_task].get("test_method", "function") if code_task else "function"
            
            # For code tasks with function test method, prepend prefix to question
            question = data[i_task]["question"]
            if code_task and test_method == "function" and "prefix" in data[i_task]:
                question = data[i_task]["prefix"] + question
            
            ar_prompts.append(build_ar_answer_prompt(
                question, 
                prm_verified_thinks[j],
                code_task=code_task,
                test_method=test_method
            ))
        
        # ========== Use transformers for AR generation (frozen model) ==========

        
        # Load AR model and tokenizer
        ar_tokenizer = AutoTokenizer.from_pretrained(ar_model_path, trust_remote_code=True)
        ar_model = AutoModelForCausalLM.from_pretrained(
            ar_model_path,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
            trust_remote_code=True
        )
        ar_model.eval()  # Set to evaluation mode (no training)
        
        # AR generation parameters
        ar_temperature = float(getattr(ar_config, "temperature", 0.3))
        ar_top_p = float(getattr(ar_config, "top_p", 0.9))
        ar_top_k = int(getattr(ar_config, "top_k", 0))
        ar_max_tokens = int(getattr(ar_config, "max_token", 1024))
        ar_batch_size = int(getattr(ar_config, "batch_size", 8))  # Process in batches
        
        do_sample = ar_temperature > 0
        
        # Generate ANSWER in batches
        ar_outputs = []
        cprint(f"Generating {len(ar_prompts)} ANSWER outputs in batches of {ar_batch_size}...", "cyan")
        
        with torch.no_grad():  # No gradient needed for AR
            for batch_start in range(0, len(ar_prompts), ar_batch_size):
                batch_end = min(batch_start + ar_batch_size, len(ar_prompts))
                batch_prompts = ar_prompts[batch_start:batch_end]
                
                # Tokenize batch
                inputs = ar_tokenizer(
                    batch_prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=2048
                ).to(ar_model.device)
                
                # Generate
                gen_kwargs = {
                    "max_new_tokens": ar_max_tokens,
                    "do_sample": do_sample,
                    "temperature": ar_temperature if do_sample else 1.0,
                    "top_p": ar_top_p,
                    "pad_token_id": ar_tokenizer.pad_token_id or ar_tokenizer.eos_token_id,
                    "eos_token_id": ar_tokenizer.eos_token_id,
                }
                if ar_top_k > 0:
                    gen_kwargs["top_k"] = ar_top_k
                
                generated_ids = ar_model.generate(**inputs, **gen_kwargs)
                
                # Decode only the generated part (not the prompt)
                for i, gen_ids in enumerate(generated_ids):
                    prompt_len = int(inputs["attention_mask"][i].sum().item())
                    output_ids = gen_ids[prompt_len:].tolist()
                    generated_text = ar_tokenizer.decode(output_ids, skip_special_tokens=True)
                    ar_outputs.append(generated_text.strip())
                
                cprint(f"  Batch {batch_start//ar_batch_size + 1}/{(len(ar_prompts) + ar_batch_size - 1)//ar_batch_size} done", "cyan")
        
        # Clean up AR model to free memory
        del ar_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        cprint(f"✓ Generated {len(ar_outputs)} ANSWER outputs from AR model", "green")
        
        # Keep references for downstream processing
        restored_outputs = ar_outputs
        restored_steps = [None] * len(ar_outputs)
        training_outputs = nar_thinks_raw
        training_steps = nar_step_maps
        tokenizer_for_length = ar_tokenizer
        
        # Store NAR thinks in data (retain existing key for compatibility)
        for j, i_task in enumerate(task_indices):
            data[i_task].setdefault("nar_thinks", [])
            data[i_task].setdefault("ar_answers", [])
            data[i_task]["nar_thinks"].append(nar_thinks_raw[j])
            data[i_task]["ar_answers"].append(ar_outputs[j])
        
        cprint("\n" + "=" * 80, "green")
        cprint("Two-Stage Generation Completed!", "green", attrs=["bold"])
        cprint("=" * 80, "green")
        
    else:
        # ========== Traditional Single-Model Generation ==========
        cprint("start generation...", "green")

        all_prompts = generation_prompts
        N = len(all_prompts)

        shuffled_idx     = list(range(N))
        random.shuffle(shuffled_idx)
        shuffled_prompts = [all_prompts[i] for i in shuffled_idx]


        print(f"[preflight] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
        print(f"[preflight] parent sees torch.cuda.device_count()={torch.cuda.device_count()}")

        cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        if cvd:
            visible_gpus = [x.strip() for x in cvd.split(",") if x.strip() != ""]
            device_ids = [int(x) for x in visible_gpus]         
        else:
            device_ids = list(range(torch.cuda.device_count()))
        
        gpu_num = len(device_ids)     
        tp = int(config.rollout.tensor_parallel_size)
        assert gpu_num >= tp, f"Visible GPUs ({gpu_num}) < tensor_parallel_size ({tp})."
        assert gpu_num >= 1, "No GPU visible"
        if tp > 1:
            ngroups = 1
        else:
            ngroups = max(1, gpu_num // max(1, tp))
        
        groups = [ device_ids[i*tp : (i+1)*tp] for i in range(ngroups) ]

        sampling_kwargs = dict(
            temperature          = config.rollout.temperature,
            topk                 = config.rollout.top_k,
            topp                 = config.rollout.top_p,
            max_tokens           = config.rollout.max_token,
            remasking_strategy   = config.rollout.remasking_strategy,
            block_length         = block_size,
            denoising_steps      = config.rollout.denoising_steps_per_block,
            dynamic_threshold    = config.rollout.dynamic_threshold
        )
        max_active_local = config.rollout.max_active

        def _chunk_by_groups(lst, ng):
            L = len(lst)
            if ng <= 1: return [lst]
            chunk_size = math.ceil(L / ng)
            return [ lst[i*chunk_size : min((i+1)*chunk_size, L)] for i in range(ng) ]

        prompt_chunks = _chunk_by_groups(shuffled_prompts, ngroups)
        index_chunks  = _chunk_by_groups(shuffled_idx,     ngroups)

        for a, b in zip(prompt_chunks, index_chunks):
            assert len(a) == len(b)

        seq_pairs = []

        if ngroups == 1:
            from jetengine_ext.llm import LLM
            from jetengine_ext.sampling_params import SamplingParams

            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, groups[0]))
            import torch
            torch.cuda.set_device(0)

            model_path = nar_model_path if use_ar_nar else os.path.expanduser(pretrained_model)
            
            if config.rollout.tensor_parallel_size > 1:
                enforce_eager = False
            else:
                enforce_eager = True
            llm = LLM(
                model_path,
                enforce_eager=enforce_eager,
                tensor_parallel_size=config.rollout.tensor_parallel_size,
                mask_token_id=151669,
                block_length=block_size
            )
            _llm = llm

            sampling_params = SamplingParams(
                temperature=config.rollout.temperature,
                topk=config.rollout.top_k,
                topp=config.rollout.top_p,
                max_tokens=config.rollout.max_token,
                remasking_strategy=config.rollout.remasking_strategy,
                block_length=block_size,
                denoising_steps=config.rollout.denoising_steps_per_block,
                dynamic_threshold=config.rollout.dynamic_threshold
            )
            try:
                outputs = llm.generate_streaming(prompt_chunks[0], sampling_params, max_active=config.rollout.max_active)
                for j, o in enumerate(outputs):
                    seq_pairs.append( (
                        index_chunks[0][j],
                        o["text"],
                        o.get("first_unmask_times", None)
                    ) )
            finally:
                _cleanup()
        else:
            ctx = mp.get_context("spawn")
            enforce_eager_local = False if tp > 1 else True

            base_port = 29000
            store_ports = [base_port + g for g in range(ngroups)]

            out_q = ctx.Queue()
            procs = []
            
            model_path = nar_model_path if use_ar_nar else os.path.expanduser(pretrained_model)
            
            for g in range(ngroups):
                if len(prompt_chunks[g]) == 0:
                    continue
                args = (
                    model_path, tp, block_size, sampling_kwargs, groups[g],
                    prompt_chunks[g], index_chunks[g],
                    enforce_eager_local, max_active_local, store_ports[g],
                )
                p = ctx.Process(target=_llm_worker_entry, args=(args, out_q), daemon=False)
                p.start()
                procs.append(p)
                _child_ps.append(p)  

            import queue, time

            results_needed = len(procs)
            results_got = 0

            while results_got < results_needed:
                try:
                    kind, payload = out_q.get(timeout=1800)
                except queue.Empty:
                    dead = [p for p in procs if not p.is_alive()]
                    if dead:
                        for p in dead:
                            print(f"[parent] worker pid={p.pid} exitcode={p.exitcode} (no result)", flush=True)
                        for p in procs:
                            if p.is_alive():
                                p.terminate()
                        for p in procs:
                            p.join(timeout=5)
                        raise RuntimeError("Some workers died without returning results. See logs above.")
                    continue

                if kind == "ok":
                    seq_pairs.extend(payload)
                    results_got += 1
                else:  # "err"
                    print(f"[parent] worker error on port {payload['port']} pid {payload['pid']}:\n{payload['traceback']}", flush=True)
                    for p in procs:
                        if p.is_alive():
                            p.terminate()
                    for p in procs:
                        p.join(timeout=5)
                    raise RuntimeError("Worker failed. See traceback above.")

            for p in procs:
                p.join()


        # ------------------- restore original order -------------------
        restored_outputs = [None] * N
        restored_steps   = [None] * N

        for item in seq_pairs:
            if len(item) == 2:
                gi, text = item
                steps = None
            else:
                gi, text, steps = item
            restored_outputs[gi] = text
            restored_steps[gi]   = steps


        for i in range(N):
            if restored_outputs[i] is None:
                restored_outputs[i] = ""
            if restored_steps[i] is None:
                restored_steps[i] = []

        cprint("generation job done!", "green")

        training_outputs = restored_outputs
        training_steps = restored_steps
        tokenizer_for_length = nar_tokenizer


    # ==================== Calculate Response Lengths ====================
    def get_token_lengths(strings, tokenizer):
        pad_token = tokenizer.pad_token
        escaped = re.escape(pad_token) if pad_token else ""
        pattern = rf"(?:{escaped})+" if escaped else ""
        remove_pattern = escaped

        collapse_re = re.compile(pattern) if pattern else None

        lengths = []
        for s in strings:
            if collapse_re:
                s_clean = collapse_re.sub(lambda _: pad_token if isinstance(pad_token, str) else '', s)
                s_clean = re.sub(remove_pattern, '', s_clean)
            else:
                s_clean = s
            lengths.append(len(tokenizer.encode(s_clean, add_special_tokens=False)))
        return lengths

    response_length = get_token_lengths(restored_outputs, tokenizer_for_length)
    mean_response_length = sum(response_length) / max(1, len(response_length))
    
    cprint(f"\nMean response length: {mean_response_length:.2f} tokens", "yellow")



    # ==================== Process Generated Outputs ====================
    for i, final_output in enumerate(restored_outputs):
        if code_task:
            if data[int(i/k_sample)]["test_method"] == "function":
                extracted_output = extract_code(prefix_list[i] + final_output)
            else:
                extracted_output = extract_code(final_output)
        else:
            extracted_output = extract_final_boxed_answer(final_output)
        
        index_i = index_list[i]
        data[index_i]["full_output"].append(training_outputs[i])
        step_map_i = training_steps[i] if training_steps and training_steps[i] is not None else []
        data[index_i]["step_map"].append(step_map_i)
        data[index_i]["extracted_output"].append(extracted_output)
        data[index_i]["response_length"].append(response_length[i])
        if use_ar_nar:
            data[index_i].setdefault("ar_full_output", [])
            data[index_i].setdefault("nar_good_thinks", [])
            data[index_i]["nar_good_thinks"].append(prm_verified_thinks[i])
            data[index_i]["ar_full_output"].append(final_output)

    # output the data
    if num_node > 1:
        output_file_name = "../" + project_name + f"/temp_data/outputs-{node_index}-" + outputs_name + ".json"
    else:
        output_file_name = "../" + project_name + "/temp_data/outputs-" + outputs_name + ".json"
    os.makedirs(os.path.dirname(output_file_name), exist_ok=True)
    with open(output_file_name, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    cprint(f"\n✓ Results saved to: {output_file_name}", "green", attrs=["bold"])