"""
CUAD v1 Dataset Ingestion Script
Converts CUAD v1 JSON into a clause-level vector knowledge base for RAG system.
"""

import json
import os
import re
import sys
from typing import List, Dict, Any

try:
    import openai
    from supabase import create_client, Client
except ImportError:
    print("ERROR: Required packages not installed.")
    print("Please install: pip install openai supabase")
    sys.exit(1)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def clean(text: str) -> str:
    """
    Clean clause text by removing newlines and excessive spaces.
    
    Args:
        text: Raw clause text
        
    Returns:
        Cleaned text with normalized whitespace
    """
    if not text:
        return ""
    
    # Replace newlines and other whitespace with single space
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    
    return text


def extract_clause_type(question: str) -> str:
    """
    Extract clause type from question by finding text inside quotes.
    
    Example:
        'Highlight the parts related to "Governing Law"...' -> 'Governing Law'
    
    Args:
        question: The question string
        
    Returns:
        Clause type extracted from quotes, or empty string if not found
    """
    # Find text inside double quotes
    match = re.search(r'"([^"]+)"', question)
    if match:
        return match.group(1)
    
    # Fallback: try single quotes
    match = re.search(r"'([^']+)'", question)
    if match:
        return match.group(1)
    
    return ""


def parse_cuad_json(json_path: str) -> List[Dict[str, Any]]:
    """
    Parse CUAD v1 JSON file and extract all valid clause spans.
    
    Args:
        json_path: Path to CUAD_v1.json file
        
    Returns:
        List of dictionaries containing clause data
    """
    print(f"Loading JSON file: {json_path}")
    
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    clauses = []
    
    # Structure: data -> data -> paragraphs -> qas -> answers
    if 'data' not in data:
        raise ValueError("JSON file does not contain 'data' key")
    
    for item in data['data']:
        for paragraph in item.get('paragraphs', []):
            for qa in paragraph.get('qas', []):
                # Only include rows where answers is non-empty
                answers = qa.get('answers', [])
                if not answers or len(answers) == 0:
                    continue
                
                # Extract clause text from first answer
                clause_text = answers[0].get('text', '')
                if not clause_text:
                    continue
                
                # Extract clause type from question
                question = qa.get('question', '')
                clause_type = extract_clause_type(question)
                
                # Skip if we couldn't extract clause type
                if not clause_type:
                    continue
                
                # Extract ID
                clause_id = qa.get('id', '')
                if not clause_id:
                    continue
                
                clauses.append({
                    'id': clause_id,
                    'clause_text': clause_text,
                    'clause_type': clause_type,
                    'question': question
                })
    
    print(f"Extracted {len(clauses)} valid clauses")
    return clauses


def generate_embeddings(texts: List[str], batch_size: int = 100) -> List[List[float]]:
    """
    Generate embeddings using OpenAI text-embedding-3-large with dimension reduction.
    
    Args:
        texts: List of texts to embed
        batch_size: Number of texts to process in each API call
        
    Returns:
        List of embedding vectors (1536 dimensions each)
    """
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable not set (should have been checked in main)")
    
    client = openai.OpenAI(api_key=api_key)
    embeddings = []
    total_batches = (len(texts) + batch_size - 1) // batch_size
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        batch_num = i // batch_size + 1
        print(f"  Generating embeddings for batch {batch_num}/{total_batches} ({len(batch)} texts, {i + len(batch)}/{len(texts)} total)...")
        
        try:
            response = client.embeddings.create(
                model="text-embedding-3-large",
                input=batch,
                dimensions=1536
            )
            
            batch_embeddings = [item.embedding for item in response.data]
            embeddings.extend(batch_embeddings)
            
        except Exception as e:
            print(f"  ERROR generating embeddings for batch: {e}")
            raise
    
    return embeddings


def insert_into_supabase(
    clauses: List[Dict[str, Any]],
    embeddings: List[List[float]],
    batch_size: int = 100
) -> None:
    """
    Insert clauses and embeddings into Supabase.
    
    Args:
        clauses: List of clause dictionaries
        embeddings: List of embedding vectors
        batch_size: Number of records to insert per batch
    """
    supabase_url = os.getenv('SUPABASE_URL')
    supabase_key = os.getenv('SUPABASE_KEY')
    
    if not supabase_url or not supabase_key:
        raise ValueError("SUPABASE_URL and SUPABASE_KEY environment variables must be set (should have been checked in main)")
    
    client: Client = create_client(supabase_url, supabase_key)
    
    total_inserted = 0
    total_errors = 0
    
    for i in range(0, len(clauses), batch_size):
        batch_clauses = clauses[i:i + batch_size]
        batch_embeddings = embeddings[i:i + batch_size]
        
        # Prepare batch data
        batch_data = []
        for clause, embedding in zip(batch_clauses, batch_embeddings):
            batch_data.append({
                'id': clause['id'],
                'embedding': embedding,
                'clause_text': clause['clause_text'],
                'clause_type': clause['clause_type'],
                'source': 'CUAD',
                'question': clause['question']
            })
        
        # Insert batch
        try:
            response = client.table('cuad_clauses').insert(batch_data).execute()
            total_inserted += len(batch_data)
            
            if (total_inserted // 500) * 500 == total_inserted:
                print(f"Progress: {total_inserted} clauses inserted...")
                
        except Exception as e:
            print(f"ERROR inserting batch {i//batch_size + 1}: {e}")
            total_errors += len(batch_data)
            # Continue with next batch instead of failing completely
            continue
    
    print(f"\nInsertion complete:")
    print(f"  Successfully inserted: {total_inserted} clauses")
    if total_errors > 0:
        print(f"  Errors: {total_errors} clauses")


def main():
    """Main ingestion function."""
    # Check required environment variables upfront
    required_env_vars = {
        'OPENAI_API_KEY': os.getenv('OPENAI_API_KEY'),
        'SUPABASE_URL': os.getenv('SUPABASE_URL'),
        'SUPABASE_KEY': os.getenv('SUPABASE_KEY')
    }
    
    missing_vars = [var for var, value in required_env_vars.items() if not value]
    if missing_vars:
        print("ERROR: Missing required environment variables:")
        for var in missing_vars:
            print(f"  - {var}")
        print("\nPlease set them before running the script:")
        print("  export OPENAI_API_KEY='your-key'")
        print("  export SUPABASE_URL='your-url'")
        print("  export SUPABASE_KEY='your-key'")
        sys.exit(1)
    
    # Get JSON file path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(script_dir, 'CUAD_v1.json')
    
    if not os.path.exists(json_path):
        print(f"ERROR: JSON file not found at {json_path}")
        sys.exit(1)
    
    # Parse JSON and extract clauses
    print("=" * 60)
    print("CUAD v1 Dataset Ingestion")
    print("=" * 60)
    
    clauses = parse_cuad_json(json_path)
    
    if not clauses:
        print("ERROR: No valid clauses found in JSON file")
        sys.exit(1)
    
    # Clean clause texts
    print("\nCleaning clause texts...")
    for clause in clauses:
        clause['clause_text'] = clean(clause['clause_text'])
    
    # Generate embeddings
    print("\nGenerating embeddings...")
    texts = [clause['clause_text'] for clause in clauses]
    embeddings = generate_embeddings(texts)
    
    if len(embeddings) != len(clauses):
        print(f"ERROR: Mismatch between clauses ({len(clauses)}) and embeddings ({len(embeddings)})")
        sys.exit(1)
    
    # Insert into Supabase
    print("\nInserting into Supabase...")
    insert_into_supabase(clauses, embeddings)
    
    print("\n" + "=" * 60)
    print("Ingestion complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()
