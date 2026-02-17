#!/usr/bin/env nix-shell
#!nix-shell -i python3 -p python3Packages.gspread python3Packages.oauth2client
"""
Script to impute missing Category values in a Google Sheet based on Description patterns,
with LLM fallback for unmatched rows. Only uses existing categories or "Unknown".
"""
import sys
import re
import os
import json
import time
from collections import Counter

import gspread
from oauth2client.service_account import ServiceAccountCredentials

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

# Google Sheets credentials file path
CREDENTIALS_FILE = env_vars.get('GOOGLE_CREDENTIALS_FILE', 'credentials.json')

def get_gsheet_client():
    """Authenticate and return a gspread client."""
    scope = [
        'https://spreadsheets.google.com/feeds',
        'https://www.googleapis.com/auth/drive'
    ]

    if not os.path.exists(CREDENTIALS_FILE):
        print(f"Error: Credentials file '{CREDENTIALS_FILE}' not found")
        print("Please download your service account JSON file and save it as 'credentials.json'")
        print("Or set GOOGLE_CREDENTIALS_FILE in .env to point to your credentials file")
        sys.exit(1)

    creds = ServiceAccountCredentials.from_json_keyfile_name(CREDENTIALS_FILE, scope)
    client = gspread.authorize(creds)
    return client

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
    """Find column indices for required fields (1-indexed for gspread)."""
    indices = {}
    for idx, val in enumerate(header_row, 1):
        val_str = str(val).strip() if val else ""
        if val_str == 'Description':
            indices['desc'] = idx
        elif val_str == 'Category':
            indices['cat'] = idx
        elif val_str == 'Amount':
            indices['amt'] = idx
    return indices

def load_and_analyze(all_data, indices):
    """Analyze data and build description-to-category mapping."""
    desc_to_categories = {}
    existing_categories = set()

    desc_idx = indices['desc'] - 1  # Convert to 0-indexed
    cat_idx = indices['cat'] - 1

    for row in all_data[1:]:  # Skip header
        description = str(row[desc_idx]).strip() if len(row) > desc_idx and row[desc_idx] else ""
        category = str(row[cat_idx]).strip() if len(row) > cat_idx and row[cat_idx] else ""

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
            # Validate categories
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

def process_batch(batch, worksheet, all_data, indices, existing_categories):
    """Process a single batch of transactions. Returns (success_count, failed_items, updates)."""
    desc_idx = indices['desc'] - 1
    amt_idx = indices.get('amt', 0) - 1 if indices.get('amt') else None
    cat_col = indices['cat']

    transactions = []
    for row_num in batch:
        row = all_data[row_num - 1]  # Convert to 0-indexed
        desc = str(row[desc_idx]).strip() if len(row) > desc_idx and row[desc_idx] else ""
        amt = str(row[amt_idx]).strip() if amt_idx is not None and len(row) > amt_idx and row[amt_idx] else ""
        transactions.append((desc, amt))

    categories = call_llm_batch(transactions, existing_categories)

    if categories and len(categories) == len(batch):
        updates = []
        for i, row_num in enumerate(batch):
            category = categories[i]
            # Queue update for batch write
            updates.append({
                'range': f'{gspread.utils.rowcol_to_a1(row_num, cat_col)}',
                'values': [[category]]
            })
            desc = transactions[i][0][:40]
            print(f"    {desc}... -> {category}", flush=True)
        return len(batch), [], updates
    else:
        return 0, batch, []

def impute_with_llm(worksheet, all_data, unmatched_rows, indices, existing_categories, batch_size=20):
    """Use LLM to categorize unmatched rows in batches with retry logic."""
    if not OPENROUTER_API_KEY:
        print("Warning: OPENROUTER_API_KEY not found in .env file", flush=True)
        return 0

    llm_count = 0
    remaining = list(unmatched_rows)
    attempt = 1
    max_attempts = 3
    all_updates = []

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

            count, failed_items, updates = process_batch(batch, worksheet, all_data, indices, existing_categories)
            llm_count += count
            all_updates.extend(updates)

            if failed_items:
                failed.extend(failed_items)
                print(f"    Batch failed, will retry {len(failed_items)} items", flush=True)

            time.sleep(0.3)

            # Batch write to Google Sheets every 10 batches to avoid quota issues
            if len(all_updates) >= 200:
                print(f"\n  Writing {len(all_updates)} rows to Google Sheet...", flush=True)
                worksheet.batch_update(all_updates)
                all_updates = []
                time.sleep(1)  # Rate limiting for Google API

        remaining = failed
        attempt += 1

    # Write remaining updates
    if all_updates:
        print(f"\n  Writing final {len(all_updates)} rows to Google Sheet...", flush=True)
        worksheet.batch_update(all_updates)

    if remaining:
        print(f"\n  {len(remaining)} items could not be categorized after {max_attempts} attempts", flush=True)

    return llm_count

def main():
    if len(sys.argv) < 2:
        print("Usage: ./impute_gsheet.py <spreadsheet_name_or_url>")
        print("")
        print("Examples:")
        print("  ./impute_gsheet.py 'My Finance Spreadsheet'")
        print("  ./impute_gsheet.py 'https://docs.google.com/spreadsheets/d/ABC123/edit'")
        print("")
        print("Make sure your service account has access to the spreadsheet.")
        sys.exit(1)

    spreadsheet_identifier = sys.argv[1]

    print("Authenticating with Google Sheets...", flush=True)
    client = get_gsheet_client()

    # Open spreadsheet by URL or name
    print(f"Opening spreadsheet...", flush=True)
    try:
        if spreadsheet_identifier.startswith('http'):
            spreadsheet = client.open_by_url(spreadsheet_identifier)
        else:
            spreadsheet = client.open(spreadsheet_identifier)
    except gspread.SpreadsheetNotFound:
        print(f"Error: Spreadsheet '{spreadsheet_identifier}' not found")
        print("Make sure the spreadsheet exists and is shared with your service account email")
        sys.exit(1)

    # Get the Transactions worksheet
    try:
        worksheet = spreadsheet.worksheet("Transactions")
        print("Using 'Transactions' sheet", flush=True)
    except gspread.WorksheetNotFound:
        print("Error: 'Transactions' worksheet not found")
        print(f"Available worksheets: {[ws.title for ws in spreadsheet.worksheets()]}")
        sys.exit(1)

    # Get all data
    print("Fetching data from Google Sheet...", flush=True)
    all_data = worksheet.get_all_values()

    if not all_data:
        print("Error: Worksheet is empty")
        sys.exit(1)

    header_row = all_data[0]
    indices = get_column_indices(header_row)

    if 'desc' not in indices or 'cat' not in indices:
        print("Error: Could not find 'Description' or 'Category' columns")
        print(f"Found columns: {header_row}")
        sys.exit(1)

    print("Analyzing existing categories...", flush=True)
    desc_to_categories, existing_categories = load_and_analyze(all_data, indices)

    print(f"Found {len(desc_to_categories)} unique description patterns with categories")
    print(f"Found {len(existing_categories)} unique categories in use")

    best_mapping = get_best_category(desc_to_categories)

    # Find rows with blank categories
    desc_idx = indices['desc'] - 1
    cat_idx = indices['cat'] - 1
    cat_col = indices['cat']

    blank_rows = []
    pattern_updates = []
    pattern_imputed = 0

    print("\nStep 1: Pattern-based imputation...", flush=True)
    for row_num, row in enumerate(all_data[1:], start=2):  # Start at row 2 (1-indexed, skip header)
        description = str(row[desc_idx]).strip() if len(row) > desc_idx and row[desc_idx] else ""
        category = str(row[cat_idx]).strip() if len(row) > cat_idx and row[cat_idx] else ""

        if not category and description:
            norm_desc = normalize_description(description)
            if norm_desc in best_mapping:
                pattern_updates.append({
                    'range': f'{gspread.utils.rowcol_to_a1(row_num, cat_col)}',
                    'values': [[best_mapping[norm_desc]]]
                })
                pattern_imputed += 1
            else:
                blank_rows.append(row_num)

    # Write pattern-matched updates
    if pattern_updates:
        print(f"Writing {pattern_imputed} pattern-matched categories to Google Sheet...", flush=True)
        # Batch update in chunks to avoid quota limits
        chunk_size = 500
        for i in range(0, len(pattern_updates), chunk_size):
            chunk = pattern_updates[i:i+chunk_size]
            worksheet.batch_update(chunk)
            if i + chunk_size < len(pattern_updates):
                time.sleep(1)

    print(f"Imputed {pattern_imputed} categories via pattern matching")
    print(f"Remaining unmatched: {len(blank_rows)} rows")

    llm_count = 0
    if blank_rows:
        print("\nStep 2: LLM-based categorization for unmatched rows...", flush=True)
        llm_count = impute_with_llm(worksheet, all_data, blank_rows, indices, existing_categories)
        print(f"\nLLM categorized {llm_count} rows", flush=True)

    print("\nDone!", flush=True)

    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Pattern-matched categories: {pattern_imputed}")
    print(f"LLM-imputed categories:     {llm_count}")
    print(f"Total imputed:              {pattern_imputed + llm_count}")

if __name__ == '__main__':
    main()
