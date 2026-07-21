"""
prepare_wildchat.py — Download WildChat and extract a prompt biometric dataset

Downloads the WildChat-1M dataset from Hugging Face, groups conversations
by hashed_ip (real user identity proxy), filters for English-only users 
with sufficient prompts, and exports in the format expected by test.py.

Requirements:
    pip install datasets

Usage:
    python prepare_wildchat.py --min-prompts 20 --max-users 500 --output dataset/wildchat_500x20.csv
    python prepare_wildchat.py --min-prompts 30 --max-users 1000 --output dataset/wildchat_1000x30.csv
"""

import argparse
import csv
import logging
from collections import defaultdict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_wildchat():
    """Load WildChat from Hugging Face (streams — no need to download full dataset)."""
    from datasets import load_dataset
    
    logger.info("Loading WildChat-1M from Hugging Face (streaming)...")
    logger.info("This may take a few minutes on first run.")
    
    # Use streaming to avoid downloading the full ~8GB dataset
    ds = load_dataset("allenai/WildChat-1M", split="train", streaming=True)
    return ds


def extract_user_prompts(ds, min_prompts=20, max_users=500, max_conversations=200_000):
    """
    Extract user prompts grouped by hashed_ip.
    
    Each conversation has multiple turns. We extract only the FIRST user 
    message per conversation — this is the user's natural prompt before
    any LLM-guided follow-up.
    
    Args:
        ds: HuggingFace dataset (streaming)
        min_prompts: Minimum number of prompts a user must have
        max_users: Maximum number of users to include
        max_conversations: Max conversations to scan (for speed)
    """
    user_prompts = defaultdict(list)
    conversations_scanned = 0
    skipped_no_ip = 0
    skipped_non_english = 0
    
    logger.info(f"Scanning up to {max_conversations:,} conversations...")
    
    for i, row in enumerate(ds):
        if i >= max_conversations:
            break
        
        if i % 10_000 == 0 and i > 0:
            logger.info(f"  Scanned {i:,} conversations, "
                       f"found {len(user_prompts):,} unique users so far")
        
        # Filter: English only
        if row.get('language', '') != 'English':
            skipped_non_english += 1
            continue
        
        # Get the conversation turns
        conversation = row.get('conversation', [])
        if not conversation:
            continue
        
        # Extract hashed_ip from the first user turn
        hashed_ip = None
        first_user_prompt = None
        
        for turn in conversation:
            if turn.get('role') == 'user':
                hashed_ip = turn.get('hashed_ip', None)
                content = turn.get('content', '').strip()
                
                # Skip empty, very short, or very long prompts
                if len(content) < 10 or len(content) > 2000:
                    break
                    
                # Skip if content is just code or a URL
                if content.startswith('http') or content.startswith('```'):
                    break
                
                first_user_prompt = content
                break  # Only take the FIRST user message
        
        if not hashed_ip:
            skipped_no_ip += 1
            continue
        
        if first_user_prompt:
            user_prompts[hashed_ip].append(first_user_prompt)
        
        conversations_scanned += 1
    
    logger.info(f"\nScan complete:")
    logger.info(f"  Conversations scanned: {conversations_scanned:,}")
    logger.info(f"  Skipped (non-English): {skipped_non_english:,}")
    logger.info(f"  Skipped (no IP hash):  {skipped_no_ip:,}")
    logger.info(f"  Total unique users:    {len(user_prompts):,}")
    
    # Filter users with enough prompts
    qualified_users = {
        uid: prompts for uid, prompts in user_prompts.items()
        if len(prompts) >= min_prompts
    }
    
    logger.info(f"  Users with >= {min_prompts} prompts: {len(qualified_users):,}")
    
    # Sort by prompt count (most active users first) and take top N
    sorted_users = sorted(qualified_users.items(), key=lambda x: len(x[1]), reverse=True)
    selected = sorted_users[:max_users]
    
    logger.info(f"  Selected top {len(selected)} users")
    if selected:
        prompt_counts = [len(p) for _, p in selected]
        logger.info(f"  Prompts per user: min={min(prompt_counts)}, "
                   f"max={max(prompt_counts)}, avg={sum(prompt_counts)/len(prompt_counts):.1f}")
    
    return selected


def export_csv(selected_users, output_path, min_prompts):
    """Export to CSV in the format expected by test.py."""
    rows = []
    
    for i, (hashed_ip, prompts) in enumerate(selected_users):
        user_id = f"U{i+1:04d}"
        # Take exactly min_prompts per user for balanced dataset
        chosen_prompts = prompts[:min_prompts]
        
        for prompt in chosen_prompts:
            rows.append({
                'user_id': user_id,
                'category': 'real_user',
                'style': 'natural',
                'prompt': prompt.replace('\n', ' ').strip()
            })
    
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['user_id', 'category', 'style', 'prompt'])
        writer.writeheader()
        writer.writerows(rows)
    
    n_users = len(selected_users)
    logger.info(f"\n✓ Saved {len(rows)} prompts ({n_users} users × {min_prompts} prompts)")
    logger.info(f"  Output: {output_path}")
    
    # Show samples
    print("\n--- Sample Prompts (showing real user diversity) ---\n")
    for uid_idx in [0, len(selected_users)//3, 2*len(selected_users)//3]:
        if uid_idx < len(selected_users):
            hashed_ip, prompts = selected_users[uid_idx]
            print(f"  User U{uid_idx+1:04d} ({len(prompts)} total prompts):")
            for p in prompts[:3]:
                print(f"    → {p[:120]}...")
            print()


def main():
    parser = argparse.ArgumentParser(
        description="Extract a prompt biometric dataset from WildChat."
    )
    parser.add_argument("--min-prompts", type=int, default=20,
                        help="Minimum prompts per user (default: 20)")
    parser.add_argument("--max-users", type=int, default=500,
                        help="Maximum number of users to include (default: 500)")
    parser.add_argument("--max-scan", type=int, default=500_000,
                        help="Max conversations to scan (default: 500000)")
    parser.add_argument("--output", type=str, 
                        default="dataset/wildchat_500x20.csv",
                        help="Output CSV path")
    args = parser.parse_args()
    
    ds = load_wildchat()
    selected = extract_user_prompts(ds, args.min_prompts, args.max_users, args.max_scan)
    
    if not selected:
        logger.error("No users found with enough prompts! Try increasing --max-scan.")
        return
    
    export_csv(selected, args.output, args.min_prompts)


if __name__ == "__main__":
    main()
