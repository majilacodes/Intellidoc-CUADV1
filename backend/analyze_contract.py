"""
Contract Analysis Pipeline
Analyzes a contract PDF using vector retrieval (CUAD) + Gemini-2.5-flash reasoning.
"""

import json
import os
import re
import sys
from typing import List, Dict, Any, Tuple
from collections import defaultdict

try:
    import pdfplumber
    import openai
    import google.generativeai as genai
    from supabase import create_client, Client
except ImportError as e:
    print("ERROR: Required packages not installed.")
    print(f"Missing: {e}")
    print("Please install: pip install pdfplumber openai google-generativeai supabase")
    sys.exit(1)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def check_env_vars() -> None:
    """Check that all required environment variables are set."""
    required = {
        'OPENAI_API_KEY': os.getenv('OPENAI_API_KEY'),
        'SUPABASE_URL': os.getenv('SUPABASE_URL'),
        'SUPABASE_KEY': os.getenv('SUPABASE_KEY'),
        'GOOGLE_API_KEY': os.getenv('GOOGLE_API_KEY')
    }
    
    missing = [var for var, value in required.items() if not value]
    if missing:
        print("ERROR: Missing required environment variables:")
        for var in missing:
            print(f"  - {var}")
        sys.exit(1)


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract full text from PDF using pdfplumber.
    
    Args:
        pdf_path: Path to PDF file
        
    Returns:
        Extracted text as string
    """
    print(f"Extracting text from PDF: {pdf_path}")
    
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    
    full_text = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, 1):
            text = page.extract_text()
            if text:
                full_text.append(text)
            print(f"  Processed page {page_num}/{len(pdf.pages)}")
    
    combined_text = "\n\n".join(full_text)
    print(f"Extracted {len(combined_text)} characters from {len(pdf.pages)} pages")
    return combined_text


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> List[str]:
    """
    Chunk text into specified word count with overlap.
    
    Args:
        text: Full text to chunk
        chunk_size: Target words per chunk
        overlap: Word overlap between chunks
        
    Returns:
        List of text chunks
    """
    words = text.split()
    chunks = []
    
    i = 0
    while i < len(words):
        chunk_words = words[i:i + chunk_size]
        chunk = " ".join(chunk_words)
        chunks.append(chunk)
        
        # Move forward by chunk_size - overlap
        i += chunk_size - overlap
    
    print(f"Created {len(chunks)} chunks (target: {chunk_size} words, overlap: {overlap} words)")
    return chunks


def generate_embedding(text: str, openai_client) -> List[float]:
    """
    Generate embedding for text using OpenAI text-embedding-3-large.
    
    Args:
        text: Text to embed
        openai_client: OpenAI client instance
        
    Returns:
        Embedding vector (1536 dimensions)
    """
    try:
        response = openai_client.embeddings.create(
            model="text-embedding-3-large",
            input=text,
            dimensions=1536
        )
        return response.data[0].embedding
    except Exception as e:
        print(f"ERROR generating embedding: {e}")
        raise


def query_supabase_vector_search(
    embedding: List[float],
    supabase_client: Client,
    top_k: int = 3
) -> List[Dict[str, Any]]:
    """
    Query Supabase using vector similarity search via RPC function.
    
    Requires the match_clauses function to be created in Supabase.
    See create_vector_search_function.sql
    """
    try:
        # Use Supabase RPC to call the match_clauses function
        response = supabase_client.rpc(
            'match_clauses',
            {
                'query_embedding': embedding,
                'match_threshold': 0.0,
                'match_count': top_k
            }
        ).execute()
        
        results = []
        if response.data:
            for row in response.data:
                results.append({
                    'clause_text': row.get('clause_text', ''),
                    'clause_type': row.get('clause_type', ''),
                    'question': row.get('question', ''),
                    'similarity': row.get('similarity', 0.0)
                })
        
        return results
    except Exception as e:
        # If RPC function doesn't exist, provide helpful error
        error_msg = str(e).lower()
        if 'function' in error_msg and 'does not exist' in error_msg:
            print(f"  ERROR: match_clauses function not found in Supabase.")
            print(f"  Please run create_vector_search_function.sql in your Supabase SQL editor.")
            print(f"  Falling back to random clause retrieval...")
        else:
            print(f"  ERROR in vector search: {e}")
            print(f"  Falling back to random clause retrieval...")
        
        # Fallback: return random clauses (not similarity-based)
        try:
            response = supabase_client.table('cuad_clauses').select(
                'clause_text, clause_type, question'
            ).limit(top_k).execute()
            
            results = []
            for row in response.data:
                results.append({
                    'clause_text': row.get('clause_text', ''),
                    'clause_type': row.get('clause_type', ''),
                    'question': row.get('question', ''),
                    'similarity': 0.0  # Unknown similarity
                })
            return results
        except Exception as e2:
            print(f"  ERROR in fallback retrieval: {e2}")
            return []


def analyze_chunk_with_gemini(
    chunk_text: str,
    retrieved_clauses: List[Dict[str, Any]],
    gemini_client
) -> List[Dict[str, Any]]:
    """
    Send chunk and retrieved clauses to Gemini for analysis.
    
    Args:
        chunk_text: The contract chunk to analyze
        retrieved_clauses: List of similar CUAD clauses
        gemini_client: Gemini client instance
        
    Returns:
        List of extracted clause dictionaries
    """
    # Format retrieved clauses for prompt
    examples_text = "\n\n".join([
        f"Example {i+1} - Clause Type: {clause['clause_type']}\n"
        f"Question: {clause.get('question', 'N/A')}\n"
        f"Clause Text: {clause['clause_text']}"
        for i, clause in enumerate(retrieved_clauses)
    ])
    
    # Build prompt
    prompt = f"""You are a legal contract reviewer.

Below is a portion of a contract.

Below that are real examples of clauses lawyers care about from other contracts.

Using those examples as references, identify which clause types appear in this contract text and extract the exact spans.

Return JSON in this format:

[
{{
"clause_type": "...",
"extracted_span": "...",
"confidence": "high/medium/low"
}}
]

Only extract spans that are clearly supported by the references.

---

CONTRACT TEXT:
{chunk_text}

---

REFERENCE EXAMPLES:
{examples_text}

---

Return only valid JSON, no additional text."""

    try:
        # Try gemini-2.5-flash first, then fallback options
        model = None
        model_names = ['gemini-2.5-flash', 'gemini-2.0-flash-exp', 'gemini-1.5-flash']
        
        for model_name in model_names:
            try:
                model = gemini_client.GenerativeModel(model_name)
                break
            except:
                continue
        
        if model is None:
            raise ValueError("Could not initialize any Gemini model")
        
        response = model.generate_content(prompt)
        
        # Extract JSON from response
        response_text = response.text.strip()
        
        # Try to extract JSON if wrapped in markdown code blocks
        json_match = re.search(r'```(?:json)?\s*(\[.*?\])\s*```', response_text, re.DOTALL)
        if json_match:
            response_text = json_match.group(1)
        else:
            # Try to find JSON array directly
            json_match = re.search(r'(\[.*?\])', response_text, re.DOTALL)
            if json_match:
                response_text = json_match.group(1)
        
        # Parse JSON
        results = json.loads(response_text)
        
        if not isinstance(results, list):
            results = [results] if results else []
        
        return results
    except json.JSONDecodeError as e:
        print(f"  WARNING: Failed to parse Gemini JSON response: {e}")
        print(f"  Response text: {response_text[:200]}...")
        return []
    except Exception as e:
        print(f"  ERROR calling Gemini: {e}")
        return []


def deduplicate_spans(clauses: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Deduplicate clause spans based on clause_type and extracted_span.
    
    Args:
        clauses: List of clause dictionaries
        
    Returns:
        Deduplicated list
    """
    seen = set()
    unique_clauses = []
    
    for clause in clauses:
        # Create a key from clause_type and normalized span
        span = clause.get('extracted_span', '').strip().lower()
        clause_type = clause.get('clause_type', '').strip().lower()
        key = (clause_type, span)
        
        if key not in seen and span:  # Only add non-empty spans
            seen.add(key)
            unique_clauses.append(clause)
    
    return unique_clauses


def merge_results(all_results: List[List[Dict[str, Any]]]) -> Dict[str, List[Dict[str, Any]]]:
    """
    Merge results from all chunks into a clause map grouped by clause_type.
    
    Args:
        all_results: List of results from each chunk
        
    Returns:
        Dictionary grouped by clause_type
    """
    clause_map = defaultdict(list)
    
    # Flatten all results
    all_clauses = []
    for chunk_results in all_results:
        all_clauses.extend(chunk_results)
    
    # Deduplicate
    unique_clauses = deduplicate_spans(all_clauses)
    
    # Group by clause_type
    for clause in unique_clauses:
        clause_type = clause.get('clause_type', 'Unknown')
        clause_map[clause_type].append(clause)
    
    return dict(clause_map)


def main():
    """Main analysis pipeline."""
    print("=" * 80)
    print("Contract Analysis Pipeline")
    print("=" * 80)
    
    # Check environment variables
    check_env_vars()
    
    # Initialize clients
    print("\nInitializing clients...")
    openai_client = openai.OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
    genai.configure(api_key=os.getenv('GOOGLE_API_KEY'))
    gemini_client = genai
    
    supabase_url = os.getenv('SUPABASE_URL')
    supabase_key = os.getenv('SUPABASE_KEY')
    supabase_client = create_client(supabase_url, supabase_key)
    
    # Get PDF path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    pdf_path = os.path.join(script_dir, 'testcontracts', 'consulting_agreement.pdf')
    
    # Step 1: Extract text from PDF
    print("\n" + "=" * 80)
    print("STEP 1: Extracting text from PDF")
    print("=" * 80)
    full_text = extract_text_from_pdf(pdf_path)
    
    # Step 2: Chunk text
    print("\n" + "=" * 80)
    print("STEP 2: Chunking text")
    print("=" * 80)
    chunks = chunk_text(full_text, chunk_size=800, overlap=150)
    
    # Step 3: Process each chunk
    print("\n" + "=" * 80)
    print("STEP 3: Processing chunks with vector retrieval + Gemini analysis")
    print("=" * 80)
    
    all_results = []
    
    for chunk_idx, chunk in enumerate(chunks, 1):
        print(f"\n--- Processing Chunk {chunk_idx}/{len(chunks)} ---")
        print(f"Chunk length: {len(chunk)} characters, {len(chunk.split())} words")
        
        # Generate embedding
        print("  Generating embedding...")
        embedding = generate_embedding(chunk, openai_client)
        
        # Retrieve similar clauses
        print("  Retrieving similar CUAD clauses...")
        retrieved_clauses = query_supabase_vector_search(embedding, supabase_client, top_k=3)
        
        if retrieved_clauses:
            clause_types = [c['clause_type'] for c in retrieved_clauses]
            print(f"  Retrieved clause types: {', '.join(clause_types)}")
        else:
            print("  WARNING: No clauses retrieved")
            retrieved_clauses = []
        
        # Analyze with Gemini
        print("  Analyzing with Gemini...")
        chunk_results = analyze_chunk_with_gemini(chunk, retrieved_clauses, gemini_client)
        
        if chunk_results:
            print(f"  Extracted {len(chunk_results)} clause(s):")
            for result in chunk_results:
                print(f"    - {result.get('clause_type', 'Unknown')} (confidence: {result.get('confidence', 'N/A')})")
        else:
            print("  No clauses extracted from this chunk")
        
        all_results.append(chunk_results)
    
    # Step 4: Merge results
    print("\n" + "=" * 80)
    print("STEP 4: Merging and deduplicating results")
    print("=" * 80)
    clause_map = merge_results(all_results)
    
    # Step 5: Print final results
    print("\n" + "=" * 80)
    print("FINAL CLAUSE MAP")
    print("=" * 80)
    
    if not clause_map:
        print("No clauses extracted from the contract.")
    else:
        print(f"\nFound {len(clause_map)} unique clause types:\n")
        
        for clause_type, clauses in sorted(clause_map.items()):
            print(f"\n{'='*60}")
            print(f"Clause Type: {clause_type}")
            print(f"{'='*60}")
            print(f"Count: {len(clauses)}\n")
            
            for i, clause in enumerate(clauses, 1):
                print(f"{i}. Confidence: {clause.get('confidence', 'N/A')}")
                print(f"   Span: {clause.get('extracted_span', 'N/A')[:200]}...")
                if len(clause.get('extracted_span', '')) > 200:
                    print(f"   (truncated, full length: {len(clause.get('extracted_span', ''))} chars)")
                print()
        
        # Print summary
        print("\n" + "=" * 80)
        print("SUMMARY")
        print("=" * 80)
        total_spans = sum(len(clauses) for clauses in clause_map.values())
        print(f"Total unique clause types: {len(clause_map)}")
        print(f"Total extracted spans: {total_spans}")
        
        # Export to JSON
        output_file = os.path.join(script_dir, 'analysis_results.json')
        with open(output_file, 'w') as f:
            json.dump(clause_map, f, indent=2)
        print(f"\nResults saved to: {output_file}")


if __name__ == '__main__':
    main()
