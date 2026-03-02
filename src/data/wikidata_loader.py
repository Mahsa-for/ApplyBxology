"""Module to load and process Wikidata as knowledge graph."""

import requests
import json
from typing import List, Dict, Tuple, Set
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class WikidataLoader:
    """Load knowledge graph from Wikidata."""
    
    ENDPOINT = "https://query.wikidata.org/sparql"
    
    # Common medical properties
    MEDICAL_PROPERTIES = {
        "P279": "subclass of",
        "P31": "instance of",
        "P780": "symptoms",
        "P2175": "treatment",
        "P494": "medical condition treated",
        "P1995": "medical condition",
    }
    
    def __init__(self, max_triples: int = 10000):
        """Initialize Wikidata loader."""
        self.max_triples = max_triples
        self.triples = []
        self.entities = {}
    
    def query_medical_entities(self, disease: str = None, limit: int = 100) -> Dict:
        """Query medical entities from Wikidata."""
        
        # If no specific disease, get common diseases
        if disease is None:
            query = """
            SELECT ?disease ?diseaseLabel WHERE {
                ?disease wdt:P31 wd:Q12136 .
                SERVICE wikibase:label { bd:serviceParam wikibase:language "en" }
            }
            LIMIT """ + str(limit)
        else:
            query = f"""
            SELECT ?entity ?entityLabel WHERE {{
                ?entity (wdt:P31|wdt:P279)* wd:Q{disease} .
                SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en" }}
            }}
            LIMIT {limit}
            """
        
        return self._execute_query(query)
    
    def query_disease_symptoms(self, disease_qid: str) -> List[Tuple[str, str, str]]:
        """Query symptoms associated with a disease."""
        query = f"""
        SELECT ?disease ?symptom ?symptomLabel WHERE {{
            wd:{disease_qid} wdt:P780 ?symptom .
            SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en" }}
        }}
        """
        
        results = self._execute_query(query)
        triples = []
        
        for result in results.get("results", {}).get("bindings", []):
            subject = result["disease"]["value"]
            object_val = result["symptom"]["value"]
            predicate = "has_symptom"
            triples.append((subject, predicate, object_val))
        
        return triples
    
    def query_disease_treatments(self, disease_qid: str) -> List[Tuple[str, str, str]]:
        """Query treatments for a disease."""
        query = f"""
        SELECT ?disease ?treatment ?treatmentLabel WHERE {{
            wd:{disease_qid} wdt:P2175 ?treatment .
            SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en" }}
        }}
        """
        
        results = self._execute_query(query)
        triples = []
        
        for result in results.get("results", {}).get("bindings", []):
            subject = result["disease"]["value"]
            object_val = result["treatment"]["value"]
            predicate = "has_treatment"
            triples.append((subject, predicate, object_val))
        
        return triples
    
    def build_kg_from_diseases(self, diseases: List[str] = None) -> List[Tuple[str, str, str]]:
        """Build knowledge graph from disease list."""
        
        if diseases is None:
            diseases = [
                "Q12078",  # pneumonia
                "Q11065",  # tuberculosis
                "Q7275",   # AIDS
                "Q2415",   # heart disease
                "Q40367",  # hypertension
            ]
        
        all_triples = []
        
        for disease_qid in diseases[:5]:  # Limit to avoid too many API calls
            logger.info(f"Querying disease: {disease_qid}")
            
            symptoms = self.query_disease_symptoms(disease_qid)
            treatments = self.query_disease_treatments(disease_qid)
            
            all_triples.extend(symptoms)
            all_triples.extend(treatments)
            
            if len(all_triples) >= self.max_triples:
                break
        
        self.triples = all_triples[:self.max_triples]
        return self.triples
    
    def _execute_query(self, query: str) -> Dict:
        """Execute SPARQL query against Wikidata."""
        try:
            params = {
                'query': query,
                'format': 'json'
            }
            headers = {
                'User-Agent': 'KG-LLM-Pipeline/1.0 (https://github.com/research; contact@example.com) Python/requests'
            }
            response = requests.get(self.ENDPOINT, params=params, headers=headers, timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"Error querying Wikidata: {e}")
            return {"results": {"bindings": []}}
    
    def save_kg(self, output_path: str):
        """Save knowledge graph to file."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w') as f:
            for triple in self.triples:
                f.write(json.dumps({"subject": triple[0], "predicate": triple[1], "object": triple[2]}) + "\n")
        
        logger.info(f"Saved {len(self.triples)} triples to {output_path}")
    
    def load_kg(self, input_path: str):
        """Load knowledge graph from file."""
        path = Path(input_path)
        
        if not path.exists():
            logger.warning(f"KG file not found: {input_path}")
            return []
        
        triples = []
        with open(path, 'r') as f:
            for line in f:
                data = json.loads(line)
                triples.append((data["subject"], data["predicate"], data["object"]))
        
        self.triples = triples
        logger.info(f"Loaded {len(triples)} triples from {input_path}")
        return triples
    
    def get_stats(self) -> Dict:
        """Get statistics about the knowledge graph."""
        subjects = set(t[0] for t in self.triples)
        predicates = set(t[1] for t in self.triples)
        objects = set(t[2] for t in self.triples)
        
        return {
            "total_triples": len(self.triples),
            "unique_subjects": len(subjects),
            "unique_predicates": len(predicates),
            "unique_objects": len(objects),
            "predicate_distribution": {p: sum(1 for t in self.triples if t[1] == p) for p in predicates}
        }
    
    def create_demo_kg(self) -> List[Tuple[str, str, str]]:
        """Create demo knowledge graph for testing when Wikidata is unavailable."""
        logger.info("Creating demo knowledge graph...")
        
        demo_triples = [
            # Diabetes
            ("diabetes", "has_symptom", "increased_thirst"),
            ("diabetes", "has_symptom", "frequent_urination"),
            ("diabetes", "has_symptom", "fatigue"),
            ("diabetes", "has_treatment", "insulin"),
            ("diabetes", "has_treatment", "metformin"),
            ("diabetes", "subclass_of", "metabolic_disease"),
            
            # Hypertension
            ("hypertension", "has_symptom", "headache"),
            ("hypertension", "has_symptom", "dizziness"),
            ("hypertension", "has_treatment", "beta_blockers"),
            ("hypertension", "has_treatment", "ace_inhibitors"),
            ("hypertension", "risk_factor_for", "heart_disease"),
            
            # Pneumonia
            ("pneumonia", "has_symptom", "cough"),
            ("pneumonia", "has_symptom", "fever"),
            ("pneumonia", "has_symptom", "chest_pain"),
            ("pneumonia", "has_treatment", "antibiotics"),
            ("pneumonia", "caused_by", "bacteria"),
            ("pneumonia", "caused_by", "virus"),
            
            # Heart disease
            ("heart_disease", "has_symptom", "chest_pain"),
            ("heart_disease", "has_symptom", "shortness_of_breath"),
            ("heart_disease", "has_treatment", "beta_blockers"),
            ("heart_disease", "has_treatment", "statins"),
            ("heart_disease", "risk_factor", "hypertension"),
            ("heart_disease", "risk_factor", "diabetes"),
            
            # Asthma
            ("asthma", "has_symptom", "wheezing"),
            ("asthma", "has_symptom", "shortness_of_breath"),
            ("asthma", "has_symptom", "cough"),
            ("asthma", "has_treatment", "inhaled_corticoste roids"),
            ("asthma", "has_treatment", "bronchodilators"),
            
            # Additional relationships
            ("metformin", "treats", "diabetes"),
            ("insulin", "treats", "diabetes"),
            ("antibiotics", "treats", "pneumonia"),
            ("statins", "treats", "heart_disease"),
            ("beta_blockers", "treats", "hypertension"),
            ("beta_blockers", "treats", "heart_disease"),
        ]
        
        self.triples = demo_triples[:self.max_triples]
        logger.info(f"Created {len(self.triples)} demo triples")
        return self.triples
