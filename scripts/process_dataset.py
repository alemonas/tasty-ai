"""
Dataset Processing Script for TastyAI
Handles large CSV file sampling and preprocessing for ChromaDB
"""
import pandas as pd
import numpy as np
import random
import logging
import sys
from pathlib import Path
from typing import Optional, Dict, Any
from tqdm import tqdm
import os

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from core.config import settings

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RecipeDatasetProcessor:
    """Handles large recipe dataset sampling and preprocessing"""
    
    def __init__(self, 
                 raw_data_path: str,
                 processed_data_path: str,
                 sample_size: int = 50000,
                 random_seed: int = 42):
        """
        Initialize the dataset processor
        
        Args:
            raw_data_path: Path to the raw CSV file
            processed_data_path: Path to save processed data
            sample_size: Number of recipes to sample
            random_seed: Random seed for reproducible sampling
        """
        self.raw_data_path = Path(raw_data_path)
        self.processed_data_path = Path(processed_data_path)
        self.sample_size = sample_size
        self.random_seed = random_seed
        
        # Set random seeds
        random.seed(random_seed)
        np.random.seed(random_seed)
        
        # Ensure output directory exists
        self.processed_data_path.parent.mkdir(parents=True, exist_ok=True)
    
    def analyze_dataset(self) -> Dict[str, Any]:
        """
        Analyze the dataset to understand its structure and size
        
        Returns:
            Dictionary with dataset statistics
        """
        logger.info("Analyzing dataset structure...")
        
        # Read first few rows to understand structure
        sample_df = pd.read_csv(self.raw_data_path, nrows=1000)
        
        # Count total rows efficiently
        logger.info("Counting total rows...")
        total_rows = sum(1 for _ in open(self.raw_data_path, 'r')) - 1  # -1 for header
        
        # Get file size
        file_size_gb = self.raw_data_path.stat().st_size / (1024**3)
        
        analysis = {
            'total_rows': total_rows,
            'file_size_gb': round(file_size_gb, 2),
            'columns': sample_df.columns.tolist(),
            'data_types': sample_df.dtypes.to_dict(),
            'sample_data': sample_df.head()
        }
        
        logger.info(f"Dataset Analysis:")
        logger.info(f"  - Total recipes: {total_rows:,}")
        logger.info(f"  - File size: {file_size_gb:.2f} GB")
        logger.info(f"  - Columns: {len(sample_df.columns)}")
        logger.info(f"  - Column names: {sample_df.columns.tolist()}")
        
        return analysis
    
    def smart_sampling(self) -> pd.DataFrame:
        """
        Perform intelligent sampling to maintain dataset diversity
        
        Returns:
            Sampled DataFrame
        """
        logger.info(f"Performing smart sampling for {self.sample_size:,} recipes...")
        
        # Strategy: Stratified sampling by cuisine/category if available
        sampled_chunks = []
        total_sampled = 0
        chunk_size = 10000
        
        # First pass: identify categories
        categories = {}
        logger.info("Identifying recipe categories...")
        
        for chunk in tqdm(pd.read_csv(self.raw_data_path, chunksize=chunk_size), 
                         desc="Analyzing categories"):
            # Look for category columns (cuisine, category, etc.)
            category_col = None
            for col in ['cuisine', 'category', 'cuisine_type', 'recipe_category']:
                if col in chunk.columns:
                    category_col = col
                    break
            
            if category_col:
                for category in chunk[category_col].dropna().unique():
                    if category not in categories:
                        categories[category] = 0
                    categories[category] += len(chunk[chunk[category_col] == category])
        
        if categories:
            logger.info(f"Found {len(categories)} categories: {list(categories.keys())[:10]}...")
            # Calculate samples per category
            samples_per_category = max(1, self.sample_size // len(categories))
        else:
            logger.info("No category column found, using random sampling")
            samples_per_category = None
        
        # Second pass: sample data
        logger.info("Sampling recipes...")
        for chunk in tqdm(pd.read_csv(self.raw_data_path, chunksize=chunk_size), 
                         desc="Sampling data"):
            
            if total_sampled >= self.sample_size:
                break
            
            # Clean chunk first
            chunk_clean = self.clean_chunk(chunk)
            
            if chunk_clean.empty:
                continue
            
            # Sample from chunk
            if categories and category_col in chunk_clean.columns:
                # Stratified sampling
                chunk_sample = pd.DataFrame()
                for category in chunk_clean[category_col].unique():
                    category_data = chunk_clean[chunk_clean[category_col] == category]
                    n_sample = min(samples_per_category, len(category_data))
                    if n_sample > 0:
                        chunk_sample = pd.concat([
                            chunk_sample, 
                            category_data.sample(n=n_sample, random_state=self.random_seed)
                        ])
            else:
                # Random sampling
                n_sample = min(self.sample_size - total_sampled, len(chunk_clean))
                chunk_sample = chunk_clean.sample(n=n_sample, random_state=self.random_seed)
            
            sampled_chunks.append(chunk_sample)
            total_sampled += len(chunk_sample)
            
            logger.info(f"Sampled: {total_sampled:,} / {self.sample_size:,}")
        
        # Combine all samples
        result_df = pd.concat(sampled_chunks, ignore_index=True)
        
        # Final sampling if we have too many
        if len(result_df) > self.sample_size:
            result_df = result_df.sample(n=self.sample_size, random_state=self.random_seed)
        
        logger.info(f"Final sample size: {len(result_df):,} recipes")
        return result_df
    
    def clean_chunk(self, chunk: pd.DataFrame) -> pd.DataFrame:
        """
        Clean a chunk of data
        
        Args:
            chunk: Raw data chunk
            
        Returns:
            Cleaned data chunk
        """
        # Remove rows with missing essential data
        essential_columns = []
        
        # Identify essential columns based on common recipe dataset patterns
        for col in chunk.columns:
            col_lower = col.lower()
            if any(keyword in col_lower for keyword in 
                   ['title', 'name', 'recipe', 'ingredient', 'instruction', 'direction']):
                essential_columns.append(col)
        
        if essential_columns:
            # Remove rows where all essential columns are null
            chunk = chunk.dropna(subset=essential_columns, how='all')
        
        # Remove duplicates based on recipe name/title
        title_cols = [col for col in chunk.columns 
                     if 'title' in col.lower() or 'name' in col.lower()]
        if title_cols:
            chunk = chunk.drop_duplicates(subset=title_cols[0])
        
        # Remove recipes with very short descriptions
        for col in chunk.columns:
            if 'instruction' in col.lower() or 'direction' in col.lower():
                chunk = chunk[chunk[col].astype(str).str.len() > 50]
                break
        
        return chunk
    
    def process_for_search(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Process the sampled data for vector search
        
        Args:
            df: Sampled DataFrame
            
        Returns:
            Processed DataFrame with searchable text
        """
        logger.info("Processing data for vector search...")
        
        # Create searchable text by combining relevant fields
        searchable_parts = []
        
        # Find relevant columns
        title_cols = [col for col in df.columns if 'title' in col.lower() or 'name' in col.lower()]
        ingredient_cols = [col for col in df.columns if 'ingredient' in col.lower()]
        instruction_cols = [col for col in df.columns if 'instruction' in col.lower() or 'direction' in col.lower()]
        cuisine_cols = [col for col in df.columns if 'cuisine' in col.lower() or 'category' in col.lower()]
        
        def create_searchable_text(row):
            parts = []
            
            # Add title
            if title_cols:
                title = str(row[title_cols[0]])
                if title and title != 'nan':
                    parts.append(f"Recipe: {title}")
            
            # Add cuisine/category
            if cuisine_cols:
                cuisine = str(row[cuisine_cols[0]])
                if cuisine and cuisine != 'nan':
                    parts.append(f"Cuisine: {cuisine}")
            
            # Add ingredients
            if ingredient_cols:
                ingredients = str(row[ingredient_cols[0]])
                if ingredients and ingredients != 'nan':
                    parts.append(f"Ingredients: {ingredients}")
            
            # Add instructions (first 500 chars)
            if instruction_cols:
                instructions = str(row[instruction_cols[0]])
                if instructions and instructions != 'nan':
                    parts.append(f"Instructions: {instructions[:500]}")
            
            return " | ".join(parts)
        
        tqdm.pandas(desc="Creating searchable text")
        df['searchable_text'] = df.progress_apply(create_searchable_text, axis=1)
        
        # Remove rows with empty searchable text
        df = df[df['searchable_text'].str.len() > 10]
        
        logger.info(f"Created searchable text for {len(df):,} recipes")
        return df
    
    def save_processed_data(self, df: pd.DataFrame) -> str:
        """
        Save processed data to file
        
        Args:
            df: Processed DataFrame
            
        Returns:
            Path to saved file
        """
        output_path = self.processed_data_path
        df.to_csv(output_path, index=False)
        
        logger.info(f"Saved processed data to: {output_path}")
        logger.info(f"Final dataset size: {len(df):,} recipes")
        
        return str(output_path)
    
    def run_full_pipeline(self) -> str:
        """
        Run the complete dataset processing pipeline
        
        Returns:
            Path to processed dataset file
        """
        logger.info("Starting TastyAI dataset processing pipeline...")
        
        # Step 1: Analyze dataset
        analysis = self.analyze_dataset()
        
        # Step 2: Sample data
        sampled_df = self.smart_sampling()
        
        # Step 3: Process for search
        processed_df = self.process_for_search(sampled_df)
        
        # Step 4: Save processed data
        output_path = self.save_processed_data(processed_df)
        
        logger.info("Dataset processing completed successfully!")
        return output_path

def main():
    """Main function to run dataset processing"""
    
    # Configuration from settings
    RAW_DATA_PATH = settings.RAW_DATA_PATH
    PROCESSED_DATA_PATH = settings.PROCESSED_DATA_PATH
    SAMPLE_SIZE = settings.SAMPLE_SIZE
    
    # Initialize processor
    processor = RecipeDatasetProcessor(
        raw_data_path=RAW_DATA_PATH,
        processed_data_path=PROCESSED_DATA_PATH,
        sample_size=SAMPLE_SIZE
    )
    
    # Run processing pipeline
    try:
        output_path = processor.run_full_pipeline()
        print(f"\n✅ Dataset processing completed!")
        print(f"📁 Processed data saved to: {output_path}")
        print(f"📊 Sample size: {SAMPLE_SIZE:,} recipes")
        print(f"\nNext steps:")
        print("1. Review the processed data")
        print("2. Set up ChromaDB")
        print("3. Generate embeddings and store in vector database")
        
    except Exception as e:
        logger.error(f"Dataset processing failed: {e}")
        raise

if __name__ == "__main__":
    main()