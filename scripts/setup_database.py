"""
Setup ChromaDB with Processed Recipe Dataset
Loads processed recipe data and creates vector embeddings
"""
import sys
import os
from pathlib import Path
from typing import Optional
import pandas as pd
import logging

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from database.vector_db import TastyAIVectorDB
from scripts.process_dataset import RecipeDatasetProcessor
from core.config import settings

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def setup_database_from_csv(csv_path: str, 
                           db_path: Optional[str] = None,
                           force_rebuild: bool = False):
    """
    Set up ChromaDB from processed CSV file
    
    Args:
        csv_path: Path to processed CSV file
        db_path: Path for ChromaDB storage (defaults to settings.CHROMA_DB_PATH)
        force_rebuild: Whether to rebuild database if it exists
    """
    logger.info("Setting up TastyAI ChromaDB...")
    
    # Use default db path from settings if not provided
    if db_path is None:
        db_path = settings.CHROMA_DB_PATH
    
    # Initialize vector database
    db = TastyAIVectorDB(db_path=db_path)
    
    # Check if database already has data
    stats = db.get_collection_stats()
    if stats["total_recipes"] > 0 and not force_rebuild:
        logger.info(f"Database already contains {stats['total_recipes']} recipes")
        logger.info("Use force_rebuild=True to rebuild the database")
        return db
    
    # Load processed data
    logger.info(f"Loading processed data from: {csv_path}")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Processed CSV file not found: {csv_path}")
    
    recipes_df = pd.read_csv(csv_path)
    logger.info(f"Loaded {len(recipes_df)} recipes from CSV")
    
    # Verify required columns
    if 'searchable_text' not in recipes_df.columns:
        raise ValueError("CSV must contain 'searchable_text' column")
    
    # Clear existing data if rebuilding
    if force_rebuild and stats["total_recipes"] > 0:
        logger.info("Rebuilding database - clearing existing data")
        db.delete_collection()
        db = TastyAIVectorDB(db_path=db_path)  # Reinitialize
    
    # Add recipes to vector database
    db.add_recipes(recipes_df)
    
    # Verify setup
    final_stats = db.get_collection_stats()
    logger.info(f"✅ Database setup complete!")
    logger.info(f"📊 Final stats: {final_stats['total_recipes']} recipes indexed")
    
    return db

def run_full_pipeline(raw_csv_path: str,
                     sample_size: Optional[int] = None,
                     force_rebuild: bool = False):
    """
    Run complete pipeline: process dataset + setup ChromaDB
    
    Args:
        raw_csv_path: Path to raw recipe CSV file
        sample_size: Number of recipes to sample (defaults to settings.SAMPLE_SIZE)
        force_rebuild: Whether to rebuild everything from scratch
    """
    logger.info("🚀 Starting TastyAI full setup pipeline...")
    
    # Use default sample size from settings if not provided
    if sample_size is None:
        sample_size = settings.SAMPLE_SIZE
    
    # Paths from settings
    processed_csv_path = settings.PROCESSED_DATA_PATH
    db_path = settings.CHROMA_DB_PATH
    
    # Step 1: Process dataset (if needed)
    if not os.path.exists(processed_csv_path) or force_rebuild:
        logger.info("📊 Step 1: Processing dataset...")
        
        processor = RecipeDatasetProcessor(
            raw_data_path=raw_csv_path,
            processed_data_path=processed_csv_path,
            sample_size=sample_size
        )
        
        processor.run_full_pipeline()
    else:
        logger.info("📊 Step 1: Using existing processed dataset")
    
    # Step 2: Setup ChromaDB
    logger.info("🔍 Step 2: Setting up ChromaDB...")
    db = setup_database_from_csv(
        csv_path=processed_csv_path,
        db_path=db_path,
        force_rebuild=force_rebuild
    )
    
    # Step 3: Test the setup
    logger.info("🧪 Step 3: Testing the setup...")
    test_search(db)
    
    logger.info("✅ Full pipeline completed successfully!")
    return db

def test_search(db: TastyAIVectorDB):
    """Test the database with sample searches"""
    
    test_queries = [
        "Italian pasta with chicken",
        "healthy vegetarian dinner",
        "quick breakfast recipe",
        "chocolate dessert",
        "spicy Asian noodles"
    ]
    
    print(f"\n🔍 Testing Search Functionality:")
    print("=" * 50)
    
    for query in test_queries:
        results = db.search_recipes(query, n_results=2)
        
        print(f"\nQuery: '{query}'")
        print(f"Found: {results['num_results']} results")
        
        for i, recipe in enumerate(results["recipes"], 1):
            # Extract title from metadata if available
            title = recipe["metadata"].get("title", "Unknown Recipe")
            if not title or title == "":
                # Try to extract from searchable text
                title = recipe["searchable_text"].split("|")[0].replace("Recipe:", "").strip()
            
            print(f"  {i}. {title[:50]}{'...' if len(title) > 50 else ''}")
            print(f"     Similarity: {recipe['similarity_score']:.3f}")
        
        print("-" * 30)

def main():
    """Main function to run the setup"""
    
    # Configuration from settings
    RAW_CSV_PATH = settings.RAW_DATA_PATH
    SAMPLE_SIZE = settings.SAMPLE_SIZE
    FORCE_REBUILD = True  # Rebuild the database
    
    print("🍳 TastyAI Database Setup")
    print("=" * 40)
    
    # Check if raw CSV exists
    if not os.path.exists(RAW_CSV_PATH):
        print(f"❌ Raw CSV file not found: {RAW_CSV_PATH}")
        print(f"Please:")
        print(f"1. Place your 2.29GB recipes.csv file in: data/raw/")
        print(f"2. Update RAW_CSV_PATH in this script if needed")
        return
    
    try:
        # Run full pipeline
        db = run_full_pipeline(
            raw_csv_path=RAW_CSV_PATH,
            sample_size=SAMPLE_SIZE,
            force_rebuild=FORCE_REBUILD
        )
        
        # Show final statistics
        stats = db.get_collection_stats()
        print(f"\n📈 Final Database Statistics:")
        for key, value in stats.items():
            print(f"  {key}: {value}")
        
        print(f"\n🎉 TastyAI database is ready!")
        print(f"Next steps:")
        print(f"1. Start building your multi-agent system")
        print(f"2. Create the preference parser agent")
        print(f"3. Build the conversation orchestrator")
        
    except Exception as e:
        logger.error(f"Setup failed: {e}")
        print(f"❌ Setup failed: {e}")
        raise

if __name__ == "__main__":
    main()