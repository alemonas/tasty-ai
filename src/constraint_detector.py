"""
Constraint Detection System for TastyAI
Extracts user preferences, dietary restrictions, and constraints from natural language
"""
import re
import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass

# Set up logging
logger = logging.getLogger(__name__)

@dataclass
class DetectionPattern:
    """Structure for constraint detection patterns"""
    category: str           # Category of constraint (allergy, diet, etc.)
    field: str             # Field in user profile to update
    patterns: List[str]     # Regex patterns to match
    confidence: float      # Confidence level of this pattern
    examples: List[str]    # Example phrases that match

class ConstraintDetector:
    """Detects and extracts user constraints from natural language messages"""
    
    def __init__(self):
        """Initialize constraint detector with predefined patterns"""
        self.detection_patterns = self._initialize_patterns()
        self.custom_patterns = []  # For user-defined patterns
        
        # Common food allergens and ingredients
        self.common_allergens = [
            "peanuts", "nuts", "tree nuts", "shellfish", "fish", "eggs", "milk", 
            "dairy", "soy", "wheat", "gluten", "sesame", "sulfites"
        ]
        
        self.diet_types = [
            "vegetarian", "vegan", "keto", "ketogenic", "paleo", "mediterranean",
            "low-carb", "low-fat", "gluten-free", "dairy-free", "sugar-free",
            "whole30", "atkins", "carnivore", "pescatarian", "flexitarian"
        ]
        
        self.cuisine_types = [
            "italian", "mexican", "chinese", "japanese", "indian", "thai",
            "french", "greek", "american", "korean", "vietnamese", "spanish",
            "middle eastern", "mediterranean", "asian", "european", "latin"
        ]
        
        logger.info("ConstraintDetector initialized with pattern matching")
    
    def extract_constraints(self, message: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Extract constraints from a user message
        
        Args:
            message: User message to analyze
            context: Optional conversation context
            
        Returns:
            Dictionary of extracted constraints
        """
        message_lower = message.lower().strip()
        extracted_constraints = {}
        
        logger.info(f"Analyzing message for constraints: '{message[:50]}...'")
        
        # Apply each detection pattern
        for pattern in self.detection_patterns:
            matches = self._apply_pattern(pattern, message_lower)
            if matches:
                category = pattern.category
                field = pattern.field
                
                if category not in extracted_constraints:
                    extracted_constraints[category] = {}
                
                if field not in extracted_constraints[category]:
                    extracted_constraints[category][field] = []
                
                extracted_constraints[category][field].extend(matches)
        
        # Clean and organize results
        clean_constraints = self._clean_extracted_constraints(extracted_constraints)
        
        # Log results
        if clean_constraints:
            logger.info(f"Extracted constraints: {clean_constraints}")
        else:
            logger.info("No constraints detected in message")
        
        return clean_constraints
    
    def detect_allergies(self, message: str) -> List[str]:
        """Specifically detect food allergies and intolerances"""
        message_lower = message.lower()
        detected_allergies = []
        
        # Direct allergy patterns
        allergy_patterns = [
            r"allergic to ([^.,;]+)",
            r"allergy to ([^.,;]+)",
            r"can't eat ([^.,;]+)",
            r"cannot eat ([^.,;]+)",
            r"avoid ([^.,;]+)",
            r"i'm allergic to ([^.,;]+)",
            r"(\w+) allergy",
            r"allergic to (\w+)",
        ]
        
        for pattern in allergy_patterns:
            matches = re.findall(pattern, message_lower)
            for match in matches:
                # Clean and validate allergen
                allergen = self._clean_allergen_text(match)
                if allergen and allergen in self.common_allergens:
                    detected_allergies.append(allergen)
        
        # Check for common allergen mentions in context
        for allergen in self.common_allergens:
            if allergen in message_lower and any(keyword in message_lower for keyword in 
                                               ["avoid", "can't", "cannot", "allergic", "no"]):
                if allergen not in detected_allergies:
                    detected_allergies.append(allergen)
        
        return list(set(detected_allergies))  # Remove duplicates
    
    def detect_diet_type(self, message: str) -> Optional[str]:
        """Detect diet type or eating pattern"""
        message_lower = message.lower()
        
        # Diet detection patterns
        diet_patterns = [
            r"i'm (vegetarian|vegan|keto|paleo|pescatarian)",
            r"i am (vegetarian|vegan|keto|paleo|pescatarian)",
            r"i follow a (\w+) diet",
            r"i eat (\w+)",
            r"on a (\w+) diet",
            r"(\w+) diet",
            r"i'm on (\w+)",
        ]
        
        for pattern in diet_patterns:
            matches = re.findall(pattern, message_lower)
            for match in matches:
                diet = match.strip()
                if diet in self.diet_types:
                    return diet
        
        # Check for diet keywords in context
        for diet in self.diet_types:
            if diet in message_lower:
                # Verify it's in diet context
                if any(keyword in message_lower for keyword in 
                      ["i'm", "i am", "diet", "eating", "follow"]):
                    return diet
        
        return None
    
    def detect_cuisine_preferences(self, message: str) -> List[str]:
        """Detect preferred cuisines"""
        message_lower = message.lower()
        detected_cuisines = []
        
        # Cuisine preference patterns
        cuisine_patterns = [
            r"i love (\w+) food",
            r"i like (\w+) cuisine",
            r"(\w+) food",
            r"something (\w+)",
            r"(\w+) recipes",
        ]
        
        for pattern in cuisine_patterns:
            matches = re.findall(pattern, message_lower)
            for match in matches:
                cuisine = match.strip()
                if cuisine in self.cuisine_types:
                    detected_cuisines.append(cuisine)
        
        # Direct cuisine mentions
        for cuisine in self.cuisine_types:
            if cuisine in message_lower:
                detected_cuisines.append(cuisine)
        
        return list(set(detected_cuisines))
    
    def detect_cooking_time_preference(self, message: str) -> Optional[str]:
        """Detect cooking time preferences"""
        message_lower = message.lower()
        
        # Quick/fast cooking indicators
        quick_patterns = [
            r"quick", r"fast", r"rapid", r"speedy", r"hurry", r"rush",
            r"don't have much time", r"short time", r"in a hurry",
            r"under \d+ minutes", r"less than \d+ minutes",
            r"quick and easy", r"fast and simple"
        ]
        
        for pattern in quick_patterns:
            if re.search(pattern, message_lower):
                return "quick"
        
        # Long/slow cooking indicators
        slow_patterns = [
            r"slow", r"long", r"take my time", r"all day",
            r"hours", r"slow cook", r"braised", r"roasted"
        ]
        
        for pattern in slow_patterns:
            if re.search(pattern, message_lower):
                return "long"
        
        return None
    
    def detect_serving_size(self, message: str) -> Optional[int]:
        """Detect number of servings needed"""
        message_lower = message.lower()
        
        # Serving size patterns
        serving_patterns = [
            r"for (\d+) people",
            r"serves (\d+)",
            r"(\d+) servings",
            r"(\d+) portions",
            r"feed (\d+)",
            r"for (\d+) persons",
        ]
        
        for pattern in serving_patterns:
            matches = re.findall(pattern, message_lower)
            if matches:
                try:
                    return int(matches[0])
                except ValueError:
                    continue
        
        # Check for family size indicators
        family_indicators = {
            "myself": 1, "me": 1, "solo": 1, "one": 1,
            "two": 2, "couple": 2, "pair": 2,
            "family": 4, "kids": 4, "children": 4,
            "party": 6, "group": 6, "crowd": 8
        }
        
        for indicator, size in family_indicators.items():
            if indicator in message_lower:
                return size
        
        return None
    
    def add_custom_pattern(self, pattern: DetectionPattern):
        """Add a custom detection pattern"""
        self.custom_patterns.append(pattern)
        logger.info(f"Added custom pattern for {pattern.category}.{pattern.field}")
    
    def get_detection_confidence(self, message: str, constraints: Dict[str, Any]) -> float:
        """Calculate confidence score for detected constraints"""
        if not constraints:
            return 0.0
        
        # Simple confidence calculation based on pattern matches
        total_patterns = len(self.detection_patterns)
        matched_patterns = 0
        
        for constraint_category in constraints.values():
            if isinstance(constraint_category, dict):
                matched_patterns += len(constraint_category)
        
        confidence = min(matched_patterns / total_patterns, 1.0)
        return round(confidence, 2)
    
    # Private helper methods
    
    def _initialize_patterns(self) -> List[DetectionPattern]:
        """Initialize predefined detection patterns"""
        patterns = []
        
        # Allergy patterns
        patterns.append(DetectionPattern(
            category="dietary",
            field="allergies",
            patterns=[
                r"allergic to ([^.,;]+)",
                r"can't eat ([^.,;]+)",
                r"(\w+) allergy",
                r"avoid ([^.,;]+)",
            ],
            confidence=0.9,
            examples=["I'm allergic to peanuts", "can't eat shellfish", "nut allergy"]
        ))
        
        # Diet type patterns  
        patterns.append(DetectionPattern(
            category="dietary",
            field="diet_type",
            patterns=[
                r"i'm (vegetarian|vegan|keto|paleo)",
                r"i follow a (\w+) diet",
                r"(\w+) diet"
            ],
            confidence=0.8,
            examples=["I'm vegetarian", "I follow a keto diet", "vegan diet"]
        ))
        
        # Cuisine preference patterns
        patterns.append(DetectionPattern(
            category="preferences",
            field="preferred_cuisines",
            patterns=[
                r"i love (\w+) food",
                r"(\w+) cuisine",
                r"something (\w+)"
            ],
            confidence=0.7,
            examples=["I love Italian food", "Chinese cuisine", "something Mexican"]
        ))
        
        # Cooking time patterns
        patterns.append(DetectionPattern(
            category="preferences", 
            field="cooking_time_preference",
            patterns=[
                r"quick", r"fast", r"don't have much time",
                r"under \d+ minutes"
            ],
            confidence=0.8,
            examples=["something quick", "don't have much time", "under 30 minutes"]
        ))
        
        return patterns
    
    def _apply_pattern(self, pattern: DetectionPattern, message: str) -> List[str]:
        """Apply a detection pattern to extract matches"""
        matches = []
        
        for regex_pattern in pattern.patterns:
            try:
                found_matches = re.findall(regex_pattern, message)
                if found_matches:
                    # Handle both single matches and tuples
                    for match in found_matches:
                        if isinstance(match, tuple):
                            matches.extend([m for m in match if m])
                        else:
                            matches.append(match)
            except re.error as e:
                logger.warning(f"Invalid regex pattern '{regex_pattern}': {e}")
        
        return matches
    
    def _clean_extracted_constraints(self, raw_constraints: Dict[str, Any]) -> Dict[str, Any]:
        """Clean and organize extracted constraints"""
        clean_constraints = {}
        
        for category, fields in raw_constraints.items():
            if isinstance(fields, dict):
                for field, values in fields.items():
                    if values:  # Only include non-empty values
                        clean_values = [self._clean_constraint_value(v) for v in values]
                        clean_values = [v for v in clean_values if v]  # Remove empty values
                        
                        if clean_values:
                            if field not in clean_constraints:
                                clean_constraints[field] = []
                            clean_constraints[field].extend(clean_values)
        
        # Remove duplicates
        for field, values in clean_constraints.items():
            clean_constraints[field] = list(set(values))
        
        return clean_constraints
    
    def _clean_constraint_value(self, value: str) -> str:
        """Clean individual constraint value"""
        if not isinstance(value, str):
            return ""
        
        # Remove extra whitespace and punctuation
        cleaned = re.sub(r'[^\w\s-]', '', value.strip().lower())
        
        # Handle multi-word constraints
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        
        return cleaned
    
    def _clean_allergen_text(self, text: str) -> str:
        """Clean allergen text for validation"""
        if not isinstance(text, str):
            return ""
        
        # Remove common words and focus on the allergen
        cleaned = text.strip().lower()
        cleaned = re.sub(r'\b(to|the|and|or|any)\b', '', cleaned)
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        
        # Map common variations
        allergen_mapping = {
            "tree nuts": "nuts",
            "dairy products": "dairy",
            "milk products": "dairy",
            "wheat products": "wheat",
            "soy products": "soy"
        }
        
        return allergen_mapping.get(cleaned, cleaned)