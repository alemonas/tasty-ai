"""
Vector Database Visualization Tool for TastyAI
Generate 2D and 3D plots to visualize recipe embeddings and clusters
"""
import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import logging

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from database.vector_db import TastyAIVectorDB

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VectorDBVisualizer:
    """Visualize recipe embeddings in 2D and 3D space"""
    
    def __init__(self, db_path: str = "./chroma_db", max_recipes: int = 1000):
        """
        Initialize visualizer
        
        Args:
            db_path: Path to ChromaDB database
            max_recipes: Maximum number of recipes to visualize (for performance)
        """
        self.db_path = db_path
        self.max_recipes = max_recipes
        self.vector_db = None
        self.embeddings = None
        self.metadata = None
        self.recipe_data = None
        
    def load_data(self):
        """Load embeddings and metadata from ChromaDB"""
        try:
            logger.info("Loading vector database...")
            self.vector_db = TastyAIVectorDB(db_path=self.db_path)
            
            # Get database stats
            stats = self.vector_db.get_collection_stats()
            total_recipes = stats["total_recipes"]
            logger.info(f"Database contains {total_recipes} recipes")
            
            # Sample recipes if too many for visualization
            sample_size = min(self.max_recipes, total_recipes)
            logger.info(f"Sampling {sample_size} recipes for visualization")
            
            # Get all data from collection
            collection = self.vector_db.collection
            results = collection.get(
                limit=sample_size,
                include=['embeddings', 'metadatas', 'documents']
            )
            
            # Extract embeddings and metadata
            self.embeddings = np.array(results['embeddings'])
            self.metadata = results['metadatas']
            self.documents = results['documents']
            
            logger.info(f"Loaded {len(self.embeddings)} recipe embeddings")
            logger.info(f"Embedding dimension: {self.embeddings.shape[1]}")
            
            # Process metadata for visualization
            self._process_metadata()
            
        except Exception as e:
            logger.error(f"Failed to load data: {e}")
            raise
    
    def _process_metadata(self):
        """Process metadata to extract useful features for visualization"""
        processed_data = []
        
        for i, meta in enumerate(self.metadata):
            recipe_info = {
                'index': i,
                'title': meta.get('title', f'Recipe {i}'),
                'ingredients_count': len(meta.get('ingredients', [])),
                'directions_count': len(meta.get('directions', [])),
                'source': meta.get('source', 'Unknown'),
            }
            
            # Extract cuisine type (simple heuristic)
            title = recipe_info['title'].lower()
            cuisine = 'Other'
            
            cuisine_keywords = {
                'Italian': ['italian', 'pasta', 'pizza', 'parmesan', 'marinara', 'alfredo'],
                'Mexican': ['mexican', 'taco', 'salsa', 'enchilada', 'burrito', 'chili'],
                'Asian': ['asian', 'stir', 'soy', 'ginger', 'sesame', 'teriyaki', 'chinese'],
                'French': ['french', 'brie', 'croissant', 'bourguignon', 'coq au vin'],
                'Indian': ['curry', 'masala', 'tikka', 'naan', 'basmati', 'turmeric'],
                'American': ['bbq', 'burger', 'meatloaf', 'mac and cheese', 'fried chicken'],
                'Mediterranean': ['mediterranean', 'olive', 'feta', 'tzatziki', 'hummus'],
                'Dessert': ['cake', 'cookie', 'pie', 'chocolate', 'vanilla', 'sweet', 'dessert']
            }
            
            for cuisine_type, keywords in cuisine_keywords.items():
                if any(keyword in title for keyword in keywords):
                    cuisine = cuisine_type
                    break
            
            recipe_info['cuisine'] = cuisine
            
            # Estimate complexity based on ingredients and directions
            complexity_score = (recipe_info['ingredients_count'] + recipe_info['directions_count']) / 2
            if complexity_score <= 5:
                complexity = 'Simple'
            elif complexity_score <= 10:
                complexity = 'Medium'
            else:
                complexity = 'Complex'
            
            recipe_info['complexity'] = complexity
            recipe_info['complexity_score'] = complexity_score
            
            processed_data.append(recipe_info)
        
        self.recipe_data = pd.DataFrame(processed_data)
        logger.info(f"Processed metadata for {len(self.recipe_data)} recipes")
        
        # Log cuisine distribution
        cuisine_counts = self.recipe_data['cuisine'].value_counts()
        logger.info(f"Cuisine distribution: {dict(cuisine_counts)}")
    
    def reduce_dimensions_pca(self, n_components=3):
        """Reduce embeddings to 2D/3D using PCA"""
        logger.info(f"Applying PCA reduction to {n_components} dimensions...")
        
        pca = PCA(n_components=n_components, random_state=42)
        reduced_embeddings = pca.fit_transform(self.embeddings)
        
        # Log explained variance
        explained_variance = pca.explained_variance_ratio_
        total_variance = sum(explained_variance)
        logger.info(f"PCA explained variance: {explained_variance}")
        logger.info(f"Total variance captured: {total_variance:.3f}")
        
        return reduced_embeddings, pca
    
    def reduce_dimensions_tsne(self, n_components=2, perplexity=30):
        """Reduce embeddings to 2D/3D using t-SNE"""
        logger.info(f"Applying t-SNE reduction to {n_components} dimensions...")
        
        # Use PCA first to reduce to 50 dimensions (t-SNE recommendation)
        if self.embeddings.shape[1] > 50:
            pca = PCA(n_components=50, random_state=42)
            pca_embeddings = pca.fit_transform(self.embeddings)
        else:
            pca_embeddings = self.embeddings
        
        tsne = TSNE(
            n_components=n_components,
            perplexity=min(perplexity, len(self.embeddings) - 1),
            random_state=42,
            init='random',
            learning_rate=200
        )
        
        reduced_embeddings = tsne.fit_transform(pca_embeddings)
        
        return reduced_embeddings, tsne
    
    def plot_2d_static(self, method='tsne', save_path=None):
        """Create static 2D plot using matplotlib"""
        logger.info(f"Creating 2D static plot using {method.upper()}...")
        
        # Get reduced embeddings
        if method.lower() == 'pca':
            reduced_emb, reducer = self.reduce_dimensions_pca(n_components=2)
        else:
            reduced_emb, reducer = self.reduce_dimensions_tsne(n_components=2)
        
        # Create plot
        plt.figure(figsize=(12, 8))
        
        # Color by cuisine
        cuisines = self.recipe_data['cuisine'].unique()
        colors = plt.cm.Set3(np.linspace(0, 1, len(cuisines)))
        
        for cuisine, color in zip(cuisines, colors):
            mask = self.recipe_data['cuisine'] == cuisine
            plt.scatter(
                reduced_emb[mask, 0], 
                reduced_emb[mask, 1],
                c=[color], 
                label=cuisine, 
                alpha=0.7,
                s=50
            )
        
        plt.xlabel(f'{method.upper()} Component 1')
        plt.ylabel(f'{method.upper()} Component 2')
        plt.title(f'Recipe Embeddings Visualization ({method.upper()} 2D)')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved plot to: {save_path}")
        
        plt.show()
        return reduced_emb
    
    def plot_3d_interactive(self, method='pca', save_path=None):
        """Create interactive 3D plot using plotly"""
        logger.info(f"Creating 3D interactive plot using {method.upper()}...")
        
        # Get reduced embeddings
        if method.lower() == 'tsne':
            reduced_emb, reducer = self.reduce_dimensions_tsne(n_components=3)
        else:
            reduced_emb, reducer = self.reduce_dimensions_pca(n_components=3)
        
        # Add coordinates to dataframe for plotly
        plot_df = self.recipe_data.copy()
        plot_df['x'] = reduced_emb[:, 0]
        plot_df['y'] = reduced_emb[:, 1]
        plot_df['z'] = reduced_emb[:, 2]
        
        # Create interactive plot
        fig = px.scatter_3d(
            data_frame=plot_df,
            x='x',
            y='y',
            z='z',
            color='cuisine',
            size='complexity_score',
            hover_name='title',
            hover_data={
                'cuisine': True,
                'complexity': True,
                'ingredients_count': True,
                'directions_count': True
            },
            title=f'Recipe Embeddings 3D Visualization ({method.upper()})',
            labels={
                'x': f'{method.upper()} Component 1',
                'y': f'{method.upper()} Component 2', 
                'z': f'{method.upper()} Component 3',
                'color': 'Cuisine Type',
                'size': 'Complexity Score'
            },
            color_discrete_sequence=px.colors.qualitative.Set3
        )
        
        fig.update_layout(
            scene=dict(
                xaxis_title=f'{method.upper()} Component 1',
                yaxis_title=f'{method.upper()} Component 2',
                zaxis_title=f'{method.upper()} Component 3',
            ),
            width=1000,
            height=800,
            title_x=0.5
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Saved interactive plot to: {save_path}")
        
        fig.show()
        return reduced_emb
    
    def plot_cuisine_clusters(self, save_path=None):
        """Create specialized cuisine cluster visualization"""
        logger.info("Creating cuisine cluster analysis...")
        
        # Use PCA for this analysis
        reduced_emb, pca = self.reduce_dimensions_pca(n_components=2)
        
        # Create subplot figure
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Plot 1: Cuisine distribution
        cuisine_counts = self.recipe_data['cuisine'].value_counts()
        axes[0, 0].pie(cuisine_counts.values, labels=cuisine_counts.index, autopct='%1.1f%%')
        axes[0, 0].set_title('Recipe Distribution by Cuisine')
        
        # Plot 2: Complexity vs Cuisine
        complexity_mapping = {'Simple': 1, 'Medium': 2, 'Complex': 3}
        self.recipe_data['complexity_num'] = self.recipe_data['complexity'].map(complexity_mapping)
        
        sns.boxplot(data=self.recipe_data, x='cuisine', y='complexity_score', ax=axes[0, 1])
        axes[0, 1].set_title('Recipe Complexity by Cuisine')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Plot 3: 2D embedding colored by cuisine
        cuisines = self.recipe_data['cuisine'].unique()
        colors = plt.cm.Set3(np.linspace(0, 1, len(cuisines)))
        
        for cuisine, color in zip(cuisines, colors):
            mask = self.recipe_data['cuisine'] == cuisine
            axes[1, 0].scatter(
                reduced_emb[mask, 0], 
                reduced_emb[mask, 1],
                c=[color], 
                label=cuisine, 
                alpha=0.7,
                s=30
            )
        
        axes[1, 0].set_xlabel('PCA Component 1')
        axes[1, 0].set_ylabel('PCA Component 2')
        axes[1, 0].set_title('Recipe Clusters by Cuisine (PCA)')
        axes[1, 0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # Plot 4: 2D embedding colored by complexity
        complexity_colors = {'Simple': 'green', 'Medium': 'orange', 'Complex': 'red'}
        
        for complexity in ['Simple', 'Medium', 'Complex']:
            mask = self.recipe_data['complexity'] == complexity
            color = complexity_colors[complexity]
            axes[1, 1].scatter(
                reduced_emb[mask, 0], 
                reduced_emb[mask, 1],
                c=color, 
                label=complexity, 
                alpha=0.7,
                s=30
            )
        
        axes[1, 1].set_xlabel('PCA Component 1')
        axes[1, 1].set_ylabel('PCA Component 2')
        axes[1, 1].set_title('Recipe Clusters by Complexity (PCA)')
        axes[1, 1].legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved cuisine cluster analysis to: {save_path}")
        
        plt.show()
    
    def analyze_recipe_similarity(self, query_recipe_title: str, top_k: int = 10):
        """Find and visualize most similar recipes to a query recipe"""
        logger.info(f"Analyzing similarity for: '{query_recipe_title}'")
        
        # Find the query recipe
        query_mask = self.recipe_data['title'].str.contains(query_recipe_title, case=False, na=False)
        
        if not query_mask.any():
            logger.error(f"Recipe '{query_recipe_title}' not found")
            return
        
        query_idx = query_mask.idxmax()
        query_embedding = self.embeddings[query_idx]
        
        # Calculate similarities
        similarities = np.dot(self.embeddings, query_embedding) / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_embedding)
        )
        
        # Get top similar recipes
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        # Create visualization
        reduced_emb, _ = self.reduce_dimensions_pca(n_components=2)
        
        plt.figure(figsize=(12, 8))
        
        # Plot all recipes in light gray
        plt.scatter(reduced_emb[:, 0], reduced_emb[:, 1], c='lightgray', alpha=0.3, s=20)
        
        # Highlight query recipe
        plt.scatter(reduced_emb[query_idx, 0], reduced_emb[query_idx, 1], 
                   c='red', s=200, marker='*', label=f'Query: {self.recipe_data.iloc[query_idx]["title"]}')
        
        # Highlight similar recipes
        similar_coords = reduced_emb[top_indices[1:]]  # Skip the query itself
        similarities_top = similarities[top_indices[1:]]
        
        scatter = plt.scatter(similar_coords[:, 0], similar_coords[:, 1], 
                            c=similarities_top, cmap='viridis', s=100, 
                            alpha=0.8, label='Similar recipes')
        
        plt.colorbar(scatter, label='Cosine Similarity')
        plt.xlabel('PCA Component 1')
        plt.ylabel('PCA Component 2')
        plt.title(f'Recipe Similarity Analysis for: "{self.recipe_data.iloc[query_idx]["title"]}"')
        plt.legend()
        
        # Annotate top 3 similar recipes
        for i, idx in enumerate(top_indices[1:4]):  # Top 3 similar (excluding query)
            plt.annotate(
                f'{i+1}. {self.recipe_data.iloc[idx]["title"][:20]}...',
                (reduced_emb[idx, 0], reduced_emb[idx, 1]),
                xytext=(10, 10), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                fontsize=8
            )
        
        plt.tight_layout()
        plt.show()
        
        # Print similarity results
        print(f"\nTop {top_k} most similar recipes to '{self.recipe_data.iloc[query_idx]['title']}':")
        print("=" * 80)
        
        for i, idx in enumerate(top_indices[:top_k]):
            recipe = self.recipe_data.iloc[idx]
            similarity = similarities[idx]
            print(f"{i+1:2d}. {recipe['title'][:50]:50} | Similarity: {similarity:.3f} | Cuisine: {recipe['cuisine']}")


def main():
    """Main function to run visualization"""
    print("🍳 TastyAI Vector Database Visualization Tool")
    print("=" * 50)
    
    # Configuration
    OUTPUT_DIR = Path("visualizations")
    OUTPUT_DIR.mkdir(exist_ok=True)
    
    # Initialize visualizer
    visualizer = VectorDBVisualizer(max_recipes=1000)  # Limit for performance
    
    try:
        # Load data
        visualizer.load_data()
        
        print("\nGenerating visualizations...")
        
        # 1. Static 2D plots
        print("\n📊 Creating 2D static plots...")
        visualizer.plot_2d_static(
            method='tsne',
            save_path=OUTPUT_DIR / "recipes_2d_tsne.png"
        )
        
        visualizer.plot_2d_static(
            method='pca',
            save_path=OUTPUT_DIR / "recipes_2d_pca.png"
        )
        
        # 2. Interactive 3D plots
        print("\n🌐 Creating 3D interactive plots...")
        visualizer.plot_3d_interactive(
            method='pca',
            save_path=OUTPUT_DIR / "recipes_3d_pca.html"
        )
        
        # 3. Cuisine cluster analysis
        print("\n🍽️ Creating cuisine cluster analysis...")
        visualizer.plot_cuisine_clusters(
            save_path=OUTPUT_DIR / "cuisine_clusters.png"
        )
        
        # 4. Recipe similarity analysis
        print("\n🔍 Analyzing recipe similarity...")
        sample_recipe = visualizer.recipe_data['title'].iloc[0]
        visualizer.analyze_recipe_similarity(sample_recipe)
        
        print(f"\n✅ Visualizations saved to: {OUTPUT_DIR.absolute()}")
        print("\nFiles created:")
        for file in OUTPUT_DIR.glob("*"):
            print(f"  - {file.name}")
            
    except Exception as e:
        logger.error(f"Visualization failed: {e}")
        raise


if __name__ == "__main__":
    main()