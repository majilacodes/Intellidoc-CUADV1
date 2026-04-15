#!/usr/bin/env python3
"""
Clean CUAD Table Script
Removes low-information clause types that pollute vector similarity search.
"""

import os
import sys

try:
    from supabase import create_client, Client
except ImportError:
    print("ERROR: Required packages not installed.")
    print("Please install: pip install supabase")
    sys.exit(1)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def main():
    """Main cleanup function."""
    print("=" * 60)
    print("CUAD Table Cleanup")
    print("=" * 60)
    
    # Check environment variables
    supabase_url = os.getenv('SUPABASE_URL')
    supabase_key = os.getenv('SUPABASE_KEY')
    
    if not supabase_url or not supabase_key:
        print("ERROR: Missing required environment variables:")
        if not supabase_url:
            print("  - SUPABASE_URL")
        if not supabase_key:
            print("  - SUPABASE_KEY")
        print("\nPlease set them before running the script:")
        print("  export SUPABASE_URL='your-url'")
        print("  export SUPABASE_KEY='your-key'")
        sys.exit(1)
    
    # Initialize Supabase client
    print("\nConnecting to Supabase...")
    supabase_client: Client = create_client(supabase_url, supabase_key)
    
    # Clause types to remove
    clause_types_to_remove = [
        "Document Name",
        "Parties",
        "Signatures",
        "Effective Date",
        "Address",
        "Title",
        "Contact Information"
    ]
    
    print(f"\nClause types to remove: {', '.join(clause_types_to_remove)}")
    
    # Count rows before deletion
    print("\nCounting rows before deletion...")
    try:
        response = supabase_client.table('cuad_clauses').select('id', count='exact').execute()
        rows_before = response.count if hasattr(response, 'count') else 0
        
        # If count not available, fetch all and count
        if rows_before == 0:
            response = supabase_client.table('cuad_clauses').select('id').execute()
            rows_before = len(response.data) if response.data else 0
    except Exception as e:
        print(f"ERROR counting rows: {e}")
        sys.exit(1)
    
    print(f"Rows before deletion: {rows_before}")
    
    # Delete rows for each clause type
    print("\nDeleting rows...")
    total_deleted = 0
    
    for clause_type in clause_types_to_remove:
        try:
            # Delete rows matching this clause type
            response = supabase_client.table('cuad_clauses').delete().eq(
                'clause_type', clause_type
            ).execute()
            
            deleted_count = len(response.data) if response.data else 0
            total_deleted += deleted_count
            print(f"  Deleted {deleted_count} rows for '{clause_type}'")
            
        except Exception as e:
            print(f"  ERROR deleting '{clause_type}': {e}")
            continue
    
    # Count rows after deletion
    print("\nCounting rows after deletion...")
    try:
        response = supabase_client.table('cuad_clauses').select('id', count='exact').execute()
        rows_after = response.count if hasattr(response, 'count') else 0
        
        # If count not available, fetch all and count
        if rows_after == 0:
            response = supabase_client.table('cuad_clauses').select('id').execute()
            rows_after = len(response.data) if response.data else 0
    except Exception as e:
        print(f"ERROR counting rows: {e}")
        rows_after = rows_before - total_deleted  # Estimate
    
    # Print summary
    print("\n" + "=" * 60)
    print("CLEANUP SUMMARY")
    print("=" * 60)
    print(f"Rows deleted: {total_deleted}")
    print(f"Rows remaining: {rows_after}")
    print(f"Rows before: {rows_before}")
    
    if rows_after == rows_before - total_deleted:
        print("\n✓ Cleanup completed successfully!")
    else:
        print(f"\n⚠ Warning: Count mismatch (expected {rows_before - total_deleted}, got {rows_after})")


if __name__ == '__main__':
    main()
