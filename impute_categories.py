#!/usr/bin/env python3
"""
Script to impute missing Category values in venner.csv based on Description patterns,
with LLM fallback for unmatched rows.
"""
import csv
import re
import os
import json
import time
from collections import Counter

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

    desc_lower = desc.lower().strip()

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

def load_and_analyze(filename):
    """Load CSV and build description-to-category mapping."""
    desc_to_categories = {}
    rows = []

    with open(filename, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)
        rows.append(header)

        for row in reader:
            rows.append(row)
            if len(row) > 3:
                description = row[2] if len(row) > 2 else ""
                category = row[3] if len(row) > 3 else ""

                if description and category:
                    norm_desc = normalize_description(description)
                    if norm_desc:
                        if norm_desc not in desc_to_categories:
                            desc_to_categories[norm_desc] = []
                        desc_to_categories[norm_desc].append(category)

    return rows, header, desc_to_categories

def get_best_category(desc_to_categories):
    """Get the most common category for each description pattern."""
    best_mapping = {}
    for desc, categories in desc_to_categories.items():
        counter = Counter(categories)
        best_mapping[desc] = counter.most_common(1)[0][0]
    return best_mapping

def get_all_categories(rows, header):
    """Get all unique categories used in the file."""
    cat_idx = header.index('Category') if 'Category' in header else 3
    categories = set()
    for row in rows[1:]:
        if len(row) > cat_idx and row[cat_idx]:
            categories.add(row[cat_idx])
    return sorted(categories)

def call_llm_batch(transactions, existing_categories):
    """Call OpenRouter API to categorize a batch of transactions."""
    import urllib.request

    categories_list = ", ".join(existing_categories)

    # Build the transactions list for the prompt
    txn_lines = []
    for i, (desc, amount) in enumerate(transactions, 1):
        txn_lines.append(f"{i}. {desc} | {amount}")
    txn_text = "\n".join(txn_lines)

    prompt = f"""Categorize these financial transactions. Use existing categories when possible, or suggest new concise ones.

Existing categories: {categories_list}

Transactions:
{txn_text}

Respond with ONLY a JSON array of categories in the same order, like: ["Groceries", "Medical", "Restaurants"]
No explanations, just the JSON array."""

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1000,
        "temperature": 0.3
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
            # Parse JSON array from response
            # Handle potential markdown code blocks
            if content.startswith("```"):
                content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            categories = json.loads(content)
            return categories
    except json.JSONDecodeError as e:
        print(f"    JSON parse error: {e}")
        print(f"    Response was: {content[:200]}")
        return None
    except Exception as e:
        print(f"    LLM error: {e}")
        return None

def impute_categories(rows, header, best_mapping):
    """Fill in blank categories based on the mapping."""
    imputed_count = 0
    unmatched = []

    desc_idx = header.index('Description') if 'Description' in header else 2
    cat_idx = header.index('Category') if 'Category' in header else 3

    for i, row in enumerate(rows[1:], start=1):
        if len(row) > cat_idx:
            category = row[cat_idx]
            description = row[desc_idx] if len(row) > desc_idx else ""

            if not category and description:
                norm_desc = normalize_description(description)
                if norm_desc in best_mapping:
                    row[cat_idx] = best_mapping[norm_desc]
                    imputed_count += 1
                else:
                    unmatched.append((i, row))

    return rows, imputed_count, unmatched

def add_llm_category_column(rows, header):
    """Add 'LLM Category' column if it doesn't exist."""
    if 'LLM Category' not in header:
        header.append('LLM Category')
        # Extend all rows to have the new column
        for row in rows[1:]:
            row.append('')
    return header.index('LLM Category')

def process_batch(batch, rows, llm_cat_idx, desc_idx, amt_idx, existing_categories):
    """Process a single batch of transactions. Returns (success_count, failed_items)."""
    transactions = []
    for row_idx, row in batch:
        desc = row[desc_idx] if len(row) > desc_idx else ""
        amt = row[amt_idx] if len(row) > amt_idx else ""
        transactions.append((desc, amt))

    categories = call_llm_batch(transactions, existing_categories)

    if categories and len(categories) == len(batch):
        count = 0
        for i, (row_idx, row) in enumerate(batch):
            category = categories[i]
            while len(rows[row_idx]) <= llm_cat_idx:
                rows[row_idx].append('')
            rows[row_idx][llm_cat_idx] = category
            count += 1
            desc = row[desc_idx][:40] if len(row) > desc_idx else ""
            print(f"    {desc}... -> {category}")
        return count, []
    else:
        return 0, batch  # Return failed items for retry

def impute_with_llm(rows, header, unmatched, existing_categories, batch_size=20):
    """Use LLM to categorize unmatched rows in batches with retry logic."""
    if not OPENROUTER_API_KEY:
        print("Warning: OPENROUTER_API_KEY not found in .env file")
        return 0

    llm_cat_idx = add_llm_category_column(rows, header)
    desc_idx = header.index('Description') if 'Description' in header else 2
    amt_idx = header.index('Amount') if 'Amount' in header else 4

    # Filter out rows that already have an LLM category
    to_process = []
    already_done = 0
    for row_idx, row in unmatched:
        if len(row) > llm_cat_idx and row[llm_cat_idx]:
            already_done += 1
        else:
            to_process.append((row_idx, row))

    if already_done:
        print(f"  Skipping {already_done} rows that already have LLM Category", flush=True)

    if not to_process:
        print("  No rows need LLM categorization", flush=True)
        return 0

    llm_count = 0
    remaining = to_process
    attempt = 1
    max_attempts = 3

    while remaining and attempt <= max_attempts:
        current_batch_size = max(5, batch_size // attempt)  # Shrink batches on retries
        total = len(remaining)
        num_batches = (total + current_batch_size - 1) // current_batch_size

        print(f"\nAttempt {attempt}: Processing {total} rows in {num_batches} batches (size={current_batch_size})...", flush=True)

        failed = []
        for batch_num in range(num_batches):
            start_idx = batch_num * current_batch_size
            end_idx = min(start_idx + current_batch_size, total)
            batch = remaining[start_idx:end_idx]

            print(f"\n  Batch {batch_num + 1}/{num_batches} ({len(batch)} transactions)...", flush=True)

            count, failed_items = process_batch(batch, rows, llm_cat_idx, desc_idx, amt_idx, existing_categories)
            llm_count += count

            if failed_items:
                failed.extend(failed_items)
                print(f"    Batch failed, will retry {len(failed_items)} items")

            time.sleep(0.3)

        remaining = failed
        attempt += 1

    if remaining:
        print(f"\n  {len(remaining)} items could not be categorized after {max_attempts} attempts")

    return llm_count

def save_csv(filename, rows):
    """Save the updated rows back to CSV."""
    # Ensure all rows have consistent length
    if rows:
        max_cols = max(len(row) for row in rows)
        for row in rows:
            while len(row) < max_cols:
                row.append('')

    print(f"  Writing {len(rows)} rows with {max_cols} columns...", flush=True)
    with open(filename, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerows(rows)
    print("  Write complete.", flush=True)

def main():
    filename = 'venner.csv'

    print("Loading and analyzing CSV file...")
    rows, header, desc_to_categories = load_and_analyze(filename)

    print(f"Found {len(desc_to_categories)} unique description patterns with categories")

    best_mapping = get_best_category(desc_to_categories)
    existing_categories = get_all_categories(rows, header)
    print(f"Found {len(existing_categories)} unique categories in use")

    cat_idx = header.index('Category') if 'Category' in header else 3
    blank_before = sum(1 for row in rows[1:] if len(row) > cat_idx and not row[cat_idx])
    print(f"Found {blank_before} rows with blank categories")

    print("\nStep 1: Pattern-based imputation...")
    rows, imputed_count, unmatched = impute_categories(rows, header, best_mapping)
    print(f"Imputed {imputed_count} categories via pattern matching")
    print(f"Remaining unmatched: {len(unmatched)} rows")

    if unmatched:
        print("\nStep 2: LLM-based categorization for unmatched rows...", flush=True)
        llm_count = impute_with_llm(rows, header, unmatched, existing_categories)
        print(f"\nLLM categorized {llm_count} rows (stored in 'LLM Category' column)", flush=True)

    print(f"\nSaving updated CSV to {filename}...", flush=True)
    save_csv(filename, rows)
    print("Done!", flush=True)

    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Pattern-matched categories: {imputed_count}")
    if unmatched:
        print(f"LLM-suggested categories:   {llm_count if 'llm_count' in dir() else 0}")
    print(f"Total rows processed:       {len(rows) - 1}")

if __name__ == '__main__':
    main()
