#!/usr/bin/env nix-shell
#!nix-shell -i python3 -p python3Packages.openpyxl
"""
Script to impute missing Category values in an xlsx file based on Description patterns,
with LLM fallback for unmatched rows. Only uses existing categories or "Unknown".
"""
import sys
import re
import os
import json
import time
from collections import Counter
from openpyxl import load_workbook

def load_env_file(filepath='.env'):
    """Load environment variables from a .env file."""
    env_vars = {}
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    env_vars[key.strip()] = value.strip()
    return env_vars

# Load environment variables
env_vars = load_env_file()
OPENROUTER_API_KEY = env_vars.get('OPENROUTER_API_KEY') or os.getenv('OPENROUTER_API_KEY')
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

def normalize_description(desc):
    """Normalize description to create a pattern key."""
    if not desc:
        return ""

    desc_lower = str(desc).lower().strip()

    patterns = [
        (r'\*[a-z0-9]+$', ''),
        (r'#\d+$', ''),
        (r'\s+x\d+$', ''),
        (r'\s+\d+$', ''),
        (r'\s+-\s*\w+$', ''),
        (r'\s+ppd id:.*$', ''),
        (r'\s+web id:.*$', ''),
        (r'\s+authdate.*$', ''),
        (r'\s+amzn\.com/bill.*$', ''),
        (r'\s+transaction #:.*$', ''),
        (r'x{2,}[0-9]+', ''),
        (r'\s+\d{2}/\d{2}$', ''),
    ]

    normalized = desc_lower
    for pattern, replacement in patterns:
        normalized = re.sub(pattern, replacement, normalized)

    normalized = ' '.join(normalized.split())
    return normalized

def get_column_indices(header_row):
    """Find column indices for required fields."""
    indices = {}
    for idx, cell in enumerate(header_row, 1):
        val = str(cell.value).strip() if cell.value else ""
        if val == 'Description':
            indices['desc'] = idx
        elif val == 'Category':
            indices['cat'] = idx
        elif val == 'Amount':
            indices['amt'] = idx
        elif val == 'Imputed':
            indices['imputed'] = idx
    return indices

def load_and_analyze(ws, indices):
    """Analyze worksheet and build description-to-category mapping."""
    desc_to_categories = {}
    existing_categories = set()

    desc_idx = indices['desc']
    cat_idx = indices['cat']

    for row_num, row in enumerate(ws.iter_rows(min_row=2), start=2):
        desc_cell = row[desc_idx - 1] if desc_idx <= len(row) else None
        cat_cell = row[cat_idx - 1] if cat_idx <= len(row) else None

        description = str(desc_cell.value).strip() if desc_cell and desc_cell.value else ""
        category = str(cat_cell.value).strip() if cat_cell and cat_cell.value else ""

        if category:
            existing_categories.add(category)
            if description:
                norm_desc = normalize_description(description)
                if norm_desc:
                    if norm_desc not in desc_to_categories:
                        desc_to_categories[norm_desc] = []
                    desc_to_categories[norm_desc].append(category)

    return desc_to_categories, existing_categories

def get_best_category(desc_to_categories):
    """Get the most common category for each description pattern."""
    best_mapping = {}
    for desc, categories in desc_to_categories.items():
        counter = Counter(categories)
        best_mapping[desc] = counter.most_common(1)[0][0]
    return best_mapping

def call_llm_batch(transactions, existing_categories):
    """Call OpenRouter API to categorize a batch of transactions."""
    import urllib.request

    categories_list = ", ".join(sorted(existing_categories))

    txn_lines = []
    for i, (desc, amount) in enumerate(transactions, 1):
        txn_lines.append(f"{i}. {desc} | {amount}")
    txn_text = "\n".join(txn_lines)

    prompt = f"""Categorize these financial transactions. You MUST use ONLY the existing categories listed below, or "Unknown" if none fit.

ALLOWED CATEGORIES (use exactly as written): {categories_list}

If no category fits well, use: Unknown

Transactions:
{txn_text}

Respond with ONLY a JSON array of categories in the same order, like: ["Groceries", "Medical", "Unknown"]
Use ONLY categories from the allowed list above, or "Unknown". No other categories allowed.
No explanations, just the JSON array."""

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1000,
        "temperature": 0.2
    }

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/categorize-finances",
        "X-Title": "Finance Categorizer"
    }

    req = urllib.request.Request(
        OPENROUTER_URL,
        data=json.dumps(payload).encode('utf-8'),
        headers=headers,
        method='POST'
    )

    try:
        with urllib.request.urlopen(req, timeout=60) as response:
            result = json.loads(response.read().decode('utf-8'))
            content = result['choices'][0]['message']['content'].strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            categories = json.loads(content)
            # Validate categories - must be in existing_categories or "Unknown"
            validated = []
            for cat in categories:
                if cat in existing_categories or cat == "Unknown":
                    validated.append(cat)
                else:
                    validated.append("Unknown")
            return validated
    except json.JSONDecodeError as e:
        print(f"    JSON parse error: {e}", flush=True)
        return None
    except Exception as e:
        print(f"    LLM error: {e}", flush=True)
        return None

def process_batch(batch, ws, indices, existing_categories):
    """Process a single batch of transactions. Returns (success_count, failed_items)."""
    desc_idx = indices['desc']
    amt_idx = indices.get('amt')
    cat_idx = indices['cat']
    imputed_idx = indices['imputed']

    transactions = []
    for row_num in batch:
        row = list(ws.iter_rows(min_row=row_num, max_row=row_num))[0]
        desc = str(row[desc_idx - 1].value).strip() if row[desc_idx - 1].value else ""
        amt = str(row[amt_idx - 1].value).strip() if amt_idx and row[amt_idx - 1].value else ""
        transactions.append((desc, amt))

    categories = call_llm_batch(transactions, existing_categories)

    if categories and len(categories) == len(batch):
        count = 0
        for i, row_num in enumerate(batch):
            category = categories[i]
            ws.cell(row=row_num, column=cat_idx, value=category)
            ws.cell(row=row_num, column=imputed_idx, value=1)
            count += 1
            desc = transactions[i][0][:40]
            print(f"    {desc}... -> {category}", flush=True)
        return count, []
    else:
        return 0, batch

def impute_with_llm(ws, unmatched_rows, indices, existing_categories, batch_size=20):
    """Use LLM to categorize unmatched rows in batches with retry logic."""
    if not OPENROUTER_API_KEY:
        print("Warning: OPENROUTER_API_KEY not found in .env file", flush=True)
        return 0

    llm_count = 0
    remaining = list(unmatched_rows)
    attempt = 1
    max_attempts = 3

    while remaining and attempt <= max_attempts:
        current_batch_size = max(5, batch_size // attempt)
        total = len(remaining)
        num_batches = (total + current_batch_size - 1) // current_batch_size

        print(f"\nAttempt {attempt}: Processing {total} rows in {num_batches} batches (size={current_batch_size})...", flush=True)

        failed = []
        for batch_num in range(num_batches):
            start_idx = batch_num * current_batch_size
            end_idx = min(start_idx + current_batch_size, total)
            batch = remaining[start_idx:end_idx]

            print(f"\n  Batch {batch_num + 1}/{num_batches} ({len(batch)} transactions)...", flush=True)

            count, failed_items = process_batch(batch, ws, indices, existing_categories)
            llm_count += count

            if failed_items:
                failed.extend(failed_items)
                print(f"    Batch failed, will retry {len(failed_items)} items", flush=True)

            time.sleep(0.3)

        remaining = failed
        attempt += 1

    if remaining:
        print(f"\n  {len(remaining)} items could not be categorized after {max_attempts} attempts", flush=True)

    return llm_count

def main():
    if len(sys.argv) < 2:
        print("Usage: ./impute_xlsx.py <filename.xlsx>")
        sys.exit(1)

    filename = sys.argv[1]

    if not os.path.exists(filename):
        print(f"Error: File '{filename}' not found")
        sys.exit(1)

    print(f"Loading {filename}...", flush=True)
    wb = load_workbook(filename)

    # Use the "Transactions" sheet
    if "Transactions" in wb.sheetnames:
        ws = wb["Transactions"]
        print("Using 'Transactions' sheet", flush=True)
    else:
        ws = wb.active
        print(f"'Transactions' sheet not found, using active sheet: {ws.title}", flush=True)

    # Get header row and find column indices
    header_row = list(ws.iter_rows(min_row=1, max_row=1))[0]
    indices = get_column_indices(header_row)

    if 'desc' not in indices or 'cat' not in indices:
        print("Error: Could not find 'Description' or 'Category' columns")
        sys.exit(1)

    # Add 'Imputed' column if it doesn't exist
    if 'imputed' not in indices:
        next_col = ws.max_column + 1
        ws.cell(row=1, column=next_col, value='Imputed')
        indices['imputed'] = next_col
        print(f"Added 'Imputed' column at position {next_col}", flush=True)

    print("Analyzing existing categories...", flush=True)
    desc_to_categories, existing_categories = load_and_analyze(ws, indices)

    print(f"Found {len(desc_to_categories)} unique description patterns with categories")
    print(f"Found {len(existing_categories)} unique categories in use")

    best_mapping = get_best_category(desc_to_categories)

    # Find rows with blank categories
    desc_idx = indices['desc']
    cat_idx = indices['cat']
    imputed_idx = indices['imputed']

    blank_rows = []
    pattern_imputed = 0

    print("\nStep 1: Pattern-based imputation...", flush=True)
    for row_num, row in enumerate(ws.iter_rows(min_row=2), start=2):
        cat_cell = row[cat_idx - 1] if cat_idx <= len(row) else None
        desc_cell = row[desc_idx - 1] if desc_idx <= len(row) else None

        category = str(cat_cell.value).strip() if cat_cell and cat_cell.value else ""
        description = str(desc_cell.value).strip() if desc_cell and desc_cell.value else ""

        if not category and description:
            norm_desc = normalize_description(description)
            if norm_desc in best_mapping:
                ws.cell(row=row_num, column=cat_idx, value=best_mapping[norm_desc])
                ws.cell(row=row_num, column=imputed_idx, value=1)
                pattern_imputed += 1
            else:
                blank_rows.append(row_num)

    print(f"Imputed {pattern_imputed} categories via pattern matching")
    print(f"Remaining unmatched: {len(blank_rows)} rows")

    llm_count = 0
    if blank_rows:
        print("\nStep 2: LLM-based categorization for unmatched rows...", flush=True)
        llm_count = impute_with_llm(ws, blank_rows, indices, existing_categories)
        print(f"\nLLM categorized {llm_count} rows", flush=True)

    print(f"\nSaving updated file to {filename}...", flush=True)
    wb.save(filename)
    print("Done!", flush=True)

    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Pattern-matched categories: {pattern_imputed}")
    print(f"LLM-imputed categories:     {llm_count}")
    print(f"Total imputed:              {pattern_imputed + llm_count}")

if __name__ == '__main__':
    main()
