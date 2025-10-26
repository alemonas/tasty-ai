"""
ChromaDB Vector Database Module for TastyAI
Handles recipe storage, embedding generation, and semantic search
"""
import chromadb
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Optional
import logging
from pathlib import Path
import json
from tqdm import tqdm
import os

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TastyAIVectorDB:
    """ChromaDB-based vector database for recipe storage and search"""
    
    def __init__(self, 
                 db_path: str = "./chroma_db",
                 collection_name: str = "tasty_recipes",
                 embedding_model: str = "all-MiniLM-L6-v2"):
        """
        Initialize the vector database
        
        Args:
            db_path: Path to store ChromaDB files
            collection_name: Name of the recipe collection
            embedding_model: Sentence transformer model for embeddings
        """
        self.db_path = Path(db_path)
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model
        
        # Create database directory
        self.db_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(path=str(self.db_path))
        
        # Initialize embedding model
        logger.info(f"Loading embedding model: {embedding_model}")
        self.embedding_model = SentenceTransformer(embedding_model)
        
        # Get or create collection
        self.collection = self._get_or_create_collection()
        
        logger.info(f"ChromaDB initialized at: {self.db_path}")
    
    def _get_or_create_collection(self):
        """Get existing collection or create new one"""
        try:
            # Try to get existing collection
            collection = self.client.get_collection(name=self.collection_name)
            logger.info(f"Found existing collection: {self.collection_name}")
            logger.info(f"Collection contains {collection.count()} recipes")
        except Exception:
            # Create new collection
            collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"description": "TastyAI recipe embeddings"}
            )
            logger.info(f"Created new collection: {self.collection_name}")
        
        return collection
    
    def generate_embeddings(self, texts: List[str], batch_size: int = 100) -> np.ndarray:
        """
        Generate embeddings for a list of texts
        
        Args:
            texts: List of text strings to embed
            batch_size: Batch size for processing
            
        Returns:
            NumPy array of embeddings
        """
        logger.info(f"Generating embeddings for {len(texts)} texts...")
        
        all_embeddings = []
        
        for i in tqdm(range(0, len(texts), batch_size), desc="Generating embeddings"):
            batch = texts[i:i + batch_size]
            batch_embeddings = self.embedding_model.encode(
                batch, 
                show_progress_bar=False,
                convert_to_numpy=True
            )
            all_embeddings.append(batch_embeddings)
        
        embeddings = np.vstack(all_embeddings)
        logger.info(f"Generated embeddings shape: {embeddings.shape}")
        
        return embeddings
    
    def add_recipes(self, recipes_df: pd.DataFrame, batch_size: int = 1000):
        """
        Add recipes to the vector database
        
        Args:
            recipes_df: DataFrame with recipe data
            batch_size: Batch size for uploading to ChromaDB
        """
        logger.info(f"Adding {len(recipes_df)} recipes to vector database...")
        
        # Ensure required columns exist
        if 'searchable_text' not in recipes_df.columns:
            raise ValueError("DataFrame must contain 'searchable_text' column")
        
        # Generate embeddings
        embeddings = self.generate_embeddings(recipes_df['searchable_text'].tolist())
        
        # Prepare data for ChromaDB
        ids = [f"recipe_{i}" for i in range(len(recipes_df))]
        documents = recipes_df['searchable_text'].tolist()
        metadatas = []
        
        # Create metadata for each recipe
        for _, row in tqdm(recipes_df.iterrows(), total=len(recipes_df), desc="Preparing metadata"):
            metadata = {}
            
            # Add all columns as metadata (except searchable_text)
            for col in recipes_df.columns:
                if col != 'searchable_text':
                    value = row[col]
                    # Convert to string and handle NaN values
                    if pd.isna(value):
                        metadata[col] = ""
                    else:
                        metadata[col] = str(value)
            
            metadatas.append(metadata)
        
        # Add to ChromaDB in batches
        total_added = 0
        for i in tqdm(range(0, len(recipes_df), batch_size), desc="Uploading to ChromaDB"):
            end_idx = min(i + batch_size, len(recipes_df))
            
            batch_ids = ids[i:end_idx]
            batch_embeddings = embeddings[i:end_idx].tolist()
            batch_documents = documents[i:end_idx]
            batch_metadatas = metadatas[i:end_idx]
            
            # Upload batch to ChromaDB
            self.collection.add(
                ids=batch_ids,
                embeddings=batch_embeddings,
                documents=batch_documents,
                metadatas=batch_metadatas
            )
            
            total_added += len(batch_ids)
            logger.info(f"Uploaded {total_added}/{len(recipes_df)} recipes")
        
        logger.info(f"✅ Successfully added {len(recipes_df)} recipes to vector database")
    
    def search_recipes(self, 
                      query: str, 
                      n_results: int = 5,
                      filter_metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Search for recipes using semantic similarity
        
        Args:
            query: Search query
            n_results: Number of results to return
            filter_metadata: Optional metadata filters
            
        Returns:
            Dictionary with search results
        """
        logger.info(f"Searching for: '{query}' (top {n_results} results)")
        
        # Generate embedding for query
        query_embedding = self.embedding_model.encode([query]).tolist()[0]
        
        # Search in ChromaDB
        search_kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"]
        }
        
        # Add metadata filter if provided
        if filter_metadata:
            search_kwargs["where"] = filter_metadata
        
        results = self.collection.query(**search_kwargs)
        
        # Format results
        formatted_results = {
            "query": query,
            "num_results": len(results["ids"][0]),
            "recipes": []
        }
        
        for i in range(len(results["ids"][0])):
            recipe = {
                "id": results["ids"][0][i],
                "similarity_score": 1 - results["distances"][0][i],  # Convert distance to similarity
                "searchable_text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i]
            }
            formatted_results["recipes"].append(recipe)
        
        logger.info(f"Found {len(formatted_results['recipes'])} matching recipes")
        return formatted_results
    
    def get_recipe_by_id(self, recipe_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a specific recipe by its ID
        
        Args:
            recipe_id: Recipe ID
            
        Returns:
            Recipe data or None if not found
        """
        try:
            result = self.collection.get(
                ids=[recipe_id],
                include=["documents", "metadatas"]
            )
            
            if result["ids"]:
                return {
                    "id": result["ids"][0],
                    "searchable_text": result["documents"][0],
                    "metadata": result["metadatas"][0]
                }
            else:
                return None
                
        except Exception as e:
            logger.error(f"Error retrieving recipe {recipe_id}: {e}")
            return None
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the recipe collection
        
        Returns:
            Dictionary with collection statistics
        """
        count = self.collection.count()
        
        # Get sample of metadata to analyze
        if count > 0:
            sample = self.collection.get(limit=min(100, count), include=["metadatas"])
            
            # Analyze metadata fields
            metadata_fields = set()
            if sample["metadatas"]:
                for metadata in sample["metadatas"]:
                    metadata_fields.update(metadata.keys())
        else:
            metadata_fields = set()
        
        stats = {
            "total_recipes": count,
            "collection_name": self.collection_name,
            "embedding_model": self.embedding_model_name,
            "database_path": str(self.db_path),
            "metadata_fields": list(metadata_fields)
        }
        
        return stats
    
    def delete_collection(self):
        """Delete the entire collection (use with caution!)"""
        logger.warning(f"Deleting collection: {self.collection_name}")
        self.client.delete_collection(name=self.collection_name)
        logger.info("Collection deleted")
    
    def export_recipes(self, output_path: str, limit: Optional[int] = None):
        """
        Export recipes from the database
        
        Args:
            output_path: Path to save exported data
            limit: Optional limit on number of recipes to export
        """
        logger.info(f"Exporting recipes to: {output_path}")
        
        # Get all recipes
        if limit:
            results = self.collection.get(limit=limit, include=["documents", "metadatas"])
        else:
            results = self.collection.get(include=["documents", "metadatas"])
        
        # Convert to DataFrame
        recipes_data = []
        for i, recipe_id in enumerate(results["ids"]):
            recipe_data = {
                "id": recipe_id,
                "searchable_text": results["documents"][i],
                **results["metadatas"][i]
            }
            recipes_data.append(recipe_data)
        
        df = pd.DataFrame(recipes_data)
        df.to_csv(output_path, index=False)
        
        logger.info(f"Exported {len(df)} recipes to {output_path}")


def main():
    """Example usage of the TastyAI Vector Database"""
    
    # Initialize database
    db = TastyAIVectorDB()
    
    # Get collection statistics
    stats = db.get_collection_stats()
    print(f"\n📊 Database Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Example search (if database has data)
    if stats["total_recipes"] > 0:
        print(f"\n🔍 Example Search:")
        # results = db.search_recipes("Italian pasta with chicken", n_results=3)
        # results = db.search_recipes("spicy Asian noodles with vegetables", n_results=3)
        # results = db.search_recipes("Comida Boliviana", n_results=3)
        # results = db.search_recipes("Busco una cena italiana que sea baja en carbohidratos", n_results=3)
        # results = db.search_recipes("I'm looking for an Italian dinner that is low in carbohydrates", n_results=3)
        results = db.search_recipes("something with bacon, eggs as a main course", n_results=3)

        
        for i, recipe in enumerate(results["recipes"], 1):
            print(f"\n{i}. Recipe ID: {recipe['id']}")
            print(f"   Title: {recipe['metadata'].get('title', 'Unknown Recipe')}")
            print(f"   Similarity: {recipe['similarity_score']:.3f}")
            print(f"   Preview: {recipe['searchable_text'][:200]}...")
    else:
        print(f"\n💡 Database is empty. Use the dataset processing script first!")
        print(f"   Run: python scripts/process_dataset.py")

if __name__ == "__main__":
    main()