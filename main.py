# main.py

import json
from llm_simulator import choose_function  # type: ignore
from decoder import extract_numbers, extract_name

# Load files
functions = json.load(open("functions_definition.json"))
prompts = json.load(open("prompts.json"))

# Build list of function names
function_names = [fn["name"] for fn in functions]

results = []

for item in prompts:
    prompt = item["prompt"]

    # Step 1: choose function
    fn_name = choose_function(prompt, function_names)

    # Step 2: extract parameters
    if fn_name == "fn_add_numbers":
        nums = extract_numbers(prompt)
        params = {"a": nums[0], "b": nums[1]}

    elif fn_name == "fn_greet":
        name = extract_name(prompt)
        params = {"name": name}

    # Step 3: store result
    results.append({
        "prompt": prompt,
        "name": fn_name,
        "parameters": params
    })

# Output
print(json.dumps(results, indent=2))
