import os
import re
from pathlib import Path
from openai import OpenAI
from tqdm import tqdm

# Initialize the OpenAI client
# Ensure you have the OPENAI_API_KEY environment variable set
# Please fill in the key and base_url
os.environ['OPENAI_API_KEY'] = "" 

try:
    client = OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY"),
        base_url="https://apic.ohmygpt.com/v1"   # Note: using base_url for proxy
    )
except Exception as e:
    print("Warning: OpenAI API Key not found.")
    client = None

def parse_metadata_files(answers_path, topics_path):
    """
    Parses dryrunanswers.txt and dryruntopics.txt to create a mapping of qID to 
    the question and ground truth answer.
    """
    metadata = {}

    # 1. Parse Questions from dryruntopics.txt
    if os.path.exists(topics_path):
        with open(topics_path, 'r', encoding='utf-8') as f:
            topics_content = f.read()
        
        topic_blocks = re.findall(r"<question>(.*?)</question>", topics_content, re.DOTALL)
        for block in topic_blocks:
            qid_match = re.search(r"<qID>(.*?)</qID>", block)
            q_match = re.search(r"<q>(.*?)</q>", block)
            if qid_match and q_match:
                metadata[qid_match.group(1).strip()] = {"question": q_match.group(1).strip()}

    # 2. Parse Ground Truth Answers from dryrunanswers.txt
    if os.path.exists(answers_path):
        with open(answers_path, 'r', encoding='utf-8') as f:
            answers_content = f.read()

        answer_blocks = re.findall(r"<question>(.*?)</question>", answers_content, re.DOTALL)
        for block in answer_blocks:
            qid_match = re.search(r"<(?:qID|aID)>(.*?)</(?:qID|aID|qID)>", block)
            a_match = re.search(r"<a>(.*?)</a>", block)
            if qid_match and a_match:
                qid = qid_match.group(1).strip()
                if qid in metadata:
                    metadata[qid]["groundtruth"] = a_match.group(1).strip()

    return metadata

def generate_judgment_instruction(question, groundtruth, prediction):
    """Generates prompt for overall answer correctness."""
    return f"""
### Evaluate if the "System Prediction" is align with the "Ground Truth Answer" and answers the "Question".

**Question:** {question}
**Ground Truth Answer:** {groundtruth}
**System Prediction:** {prediction}

**Judgment Criteria:**
1. Output "YES" if it provides the same information as the ground truth.
2. Output "NO" if it contradicts the ground truth.
3. Minor phrasing differences are acceptable as long as the core fact remains accurate. Only output "YES" or "NO".

**Result (YES/NO):**
""".strip()

def generate_nugget_relevance_instruction(question, groundtruth, nugget):
    """Generates prompt for nugget relevance."""
    return f"""
### Evaluate if the "Nugget" helps provide the correct answer or contains information that supports the "Ground Truth Answer".

**Question:** {question}
**Ground Truth Answer:** {groundtruth}
**Nugget:** {nugget}

**Judgment Criteria:**
1. Output "R" (Relevant) if the nugget provides information that helps answer the question correctly or matches part of the ground truth.
2. Output "N" (Not Relevant) if the nugget is irrelevant, misleading, or does not support the ground truth.
3. Only output "R" or "N".

**Result (R/N):**
""".strip()

def call_openai_evaluator(instruction, model="gpt-4o", valid_responses=None):
    """Calls OpenAI and validates response."""
    if valid_responses is None: valid_responses = ["YES", "NO"]
    if not client or not client.api_key: return ""
    
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": f"You are a precise evaluator. Respond only with {', '.join(valid_responses)}."},
                {"role": "user", "content": instruction}
            ],
            temperature=0
        )
        res = response.choices[0].message.content.strip().upper()
        if res in valid_responses: return res
        print(f"[Error] Unexpected LLM output: '{res}'. Expected {valid_responses}.")
    except Exception as e:
        print(f"[Error] API call failed: {e}")
    return ""

def process_and_evaluate_marked_files(base_dir="marked", output_base="evaluation_output", metadata=None):
    """
    Processes all .marked files, performs LLM evaluation with a progress bar, 
    and writes the output to the target directory.
    """
    marked_root = Path(base_dir)
    output_root = Path(output_base)
    entry_pattern = re.compile(r"(<D(\d+)>)(.*?)(</D\2>)", re.DOTALL)

    if not marked_root.exists():
        print(f"[Error] Source directory '{base_dir}' not found.")
        return

    # 1. Gather all files and pre-calculate total LLM evaluations
    all_marked_files = list(marked_root.rglob("*.marked"))
    total_evals = 0
    
    for file_path in all_marked_files:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        blocks = entry_pattern.findall(content)
        for _, _, body, _ in blocks:
            lines = body.strip().split('\n')
            if not lines: continue
            total_evals += 1  # Answer evaluation
            for line in lines[1:]:
                parts = line.split(';')
                if parts and not parts[0].strip().startswith('B'):
                    total_evals += 1  # Nugget evaluation

    # 2. Process files with a global progress bar
    with tqdm(total=total_evals, desc="Evaluating LLM Progress") as pbar:
        for marked_file in all_marked_files:
            rel_path = marked_file.relative_to(marked_root)
            target_file_path = output_root / rel_path.parent / f"{marked_file.name}.output"
            target_file_path.parent.mkdir(parents=True, exist_ok=True)

            with open(marked_file, 'r', encoding='utf-8') as f:
                content = f.read()

            def evaluate_block(match):
                opening_tag = match.group(1)
                entry_id_num = match.group(2)
                block_body = match.group(3)
                closing_tag = match.group(4)
                
                qid = f"D{entry_id_num}"
                q_text = metadata.get(qid, {}).get("question", "")
                gt_text = metadata.get(qid, {}).get("groundtruth", "")

                lines = block_body.strip().split('\n')
                if not lines: return match.group(0)

                # Process Answer Line
                ans_parts = lines[0].strip().split(';')
                ans_content = ans_parts[0]
                ans_prompt = generate_judgment_instruction(q_text, gt_text, ans_content)
                ans_result = call_openai_evaluator(ans_prompt, valid_responses=["YES", "NO"])
                pbar.update(1)
                
                lines[0] = f"{lines[0].strip()};{ans_result if ans_result else 'ERROR'}"

                # Process Nugget Lines
                for i in range(1, len(lines)):
                    line = lines[i].strip()
                    if not line: continue
                    parts = line.split(';')
                    
                    if parts[0].startswith('B'):
                        continue
                    else:
                        nugget_text = parts[-1].strip()
                        nugget_prompt = generate_nugget_relevance_instruction(q_text, gt_text, nugget_text)
                        nugget_result = call_openai_evaluator(nugget_prompt, valid_responses=["R", "N"])
                        pbar.update(1)
                        
                        if nugget_result:
                            parts[0] = f"{nugget_result}{parts[0]}"
                        else:
                            parts[0] = f"ERROR{parts[0]}"
                        
                        lines[i] = ";".join(parts)

                return f"{opening_tag}\n" + "\n".join(lines) + f"\n{closing_tag}"

            new_content = entry_pattern.sub(evaluate_block, content)

            with open(target_file_path, 'w', encoding='utf-8') as f:
                f.write(new_content)

if __name__ == "__main__":
    # 1. Load context data
    meta_data = parse_metadata_files("dryrunanswers.txt", "dryruntopics.txt")
    
    # 2. Start full evaluation and output generation
    process_and_evaluate_marked_files(
        base_dir="marked", 
        output_base="evaluation_output", 
        metadata=meta_data
    )
    print("\nEvaluation complete. Check the 'evaluation_output' folder.")