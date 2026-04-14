"""
Hierarchical Triplet Dataset Generator
Generates all 9 combinations of Evidence (E) and Description (D) triplets
"""

import json
import random
import logging
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from itertools import combinations, product
import numpy as np
from tqdm import tqdm


@dataclass
class TripletRecord:
    """Single triplet with metadata"""
    anchor_text: str
    anchor_type: str  # 'evidence' or 'description'
    anchor_dx_code: str
    positive_text: str
    positive_type: str
    positive_dx_code: str
    negative_text: str
    negative_type: str
    negative_dx_code: str
    triplet_pattern: str  # e.g., 'E-E-E', 'E-D-D'
    

class HierarchicalTripletGenerator:
    """
    Generates all 9 combinations of Evidence/Description triplets
    """
    
    def __init__(self, 
                 max_triplets_per_pattern: int = 10000,
                 sampling_ratios: Optional[Dict[str, float]] = None):
        """
        Args:
            max_triplets_per_pattern: Maximum triplets for each pattern
            sampling_ratios: Ratio for each pattern (must sum to 1.0)
        """
        self.max_triplets_per_pattern = max_triplets_per_pattern
        
        # Default sampling ratios (can be adjusted based on your needs)
        self.sampling_ratios = sampling_ratios or {
            'E-E-E': 0.20,  # Evidence similarity learning
            'E-E-D': 0.10,  # Evidence similar, away from other descriptions
            'E-D-E': 0.15,  # Evidence to its description, away from other evidence
            'E-D-D': 0.15,  # Evidence to its description, away from other descriptions
            'D-E-E': 0.10,  # Description to its evidence, away from other evidence
            'D-E-D': 0.05,  # Description to its evidence, away from other descriptions
            'D-D-E': 0.05,  # Description similarity, away from evidence
            'D-D-D': 0.10,  # Description separation
            'D-E-D': 0.10,  # Description to evidence, away from other descriptions
        }
        
        self.logger = logging.getLogger(__name__)
        
        # Data structures (will be populated by prepare_data)
        self.evidence_by_dx = defaultdict(list)
        self.descriptions_by_dx = {}
        self.all_dx_codes = []
        
    def prepare_data(self, evidence_records: List[Dict]):
        """
        Prepare data structures from evidence records
        
        Expected format of evidence_records:
        {
            'dx_code': 'I20.9',
            'dx_description': 'Angina pectoris, unspecified',
            'evidence_text': 'chest pain',
            'chart_id': '...',
            ...
        }
        """
        self.logger.info("Preparing data structures...")
        
        for record in evidence_records:
            dx_code = record['dx_code']
            dx_description = record['dx_description']
            evidence_text = record.get('evidence_text', '').strip()
            
            # Skip empty evidence
            if not evidence_text:
                continue
            
            # Store evidence
            self.evidence_by_dx[dx_code].append(evidence_text)
            
            # Store description (one per dx_code)
            if dx_code not in self.descriptions_by_dx:
                self.descriptions_by_dx[dx_code] = dx_description
        
        # Get all unique DX codes
        self.all_dx_codes = list(self.evidence_by_dx.keys())
        
        # Remove duplicates within each DX code
        for dx_code in self.all_dx_codes:
            self.evidence_by_dx[dx_code] = list(set(self.evidence_by_dx[dx_code]))
        
        self.logger.info(f"Prepared data for {len(self.all_dx_codes)} DX codes")
        self.logger.info(f"Total unique evidences: {sum(len(v) for v in self.evidence_by_dx.values())}")
        
    def generate_all_triplets(self) -> List[TripletRecord]:
        """Generate all 9 types of triplets"""
        
        all_triplets = []
        
        # Generate each pattern
        patterns = [
            ('E-E-E', self._generate_E_E_E),
            ('E-E-D', self._generate_E_E_D),
            ('E-D-E', self._generate_E_D_E),
            ('E-D-D', self._generate_E_D_D),
            ('D-E-E', self._generate_D_E_E),
            ('D-E-D', self._generate_D_E_D),
            ('D-D-E', self._generate_D_D_E),
            ('D-D-D', self._generate_D_D_D),
        ]
        
        for pattern_name, generator_func in patterns:
            self.logger.info(f"Generating {pattern_name} triplets...")
            
            # Calculate how many triplets for this pattern
            target_count = int(self.max_triplets_per_pattern * 
                             self.sampling_ratios.get(pattern_name, 0.1))
            
            # Generate triplets
            pattern_triplets = generator_func(target_count)
            
            self.logger.info(f"  Generated {len(pattern_triplets)} {pattern_name} triplets")
            all_triplets.extend(pattern_triplets)
        
        # Shuffle all triplets
        random.shuffle(all_triplets)
        
        self.logger.info(f"Total triplets generated: {len(all_triplets)}")
        
        return all_triplets
    
    def _generate_E_E_E(self, max_count: int) -> List[TripletRecord]:
        """Evidence - Evidence - Evidence"""
        triplets = []
        
        for dx_code in self.all_dx_codes:
            evidences = self.evidence_by_dx[dx_code]
            
            if len(evidences) < 2:
                continue
            
            # Positive pairs from same DX
            for e1, e2 in combinations(evidences, 2):
                # Negative from different DX
                neg_dx = self._get_different_dx(dx_code)
                if not neg_dx:
                    continue
                    
                neg_evidence = random.choice(self.evidence_by_dx[neg_dx])
                
                triplets.append(TripletRecord(
                    anchor_text=e1,
                    anchor_type='evidence',
                    anchor_dx_code=dx_code,
                    positive_text=e2,
                    positive_type='evidence',
                    positive_dx_code=dx_code,
                    negative_text=neg_evidence,
                    negative_type='evidence',
                    negative_dx_code=neg_dx,
                    triplet_pattern='E-E-E'
                ))
                
                if len(triplets) >= max_count:
                    return triplets[:max_count]
        
        return triplets
    
    def _generate_E_E_D(self, max_count: int) -> List[TripletRecord]:
        """Evidence - Evidence - Description (different DX)"""
        triplets = []
        
        for dx_code in self.all_dx_codes:
            evidences = self.evidence_by_dx[dx_code]
            
            if len(evidences) < 2:
                continue
            
            for e1, e2 in combinations(evidences, 2):
                # Negative description from different DX
                neg_dx = self._get_different_dx(dx_code)
                if not neg_dx:
                    continue
                    
                neg_description = self.descriptions_by_dx[neg_dx]
                
                triplets.append(TripletRecord(
                    anchor_text=e1,
                    anchor_type='evidence',
                    anchor_dx_code=dx_code,
                    positive_text=e2,
                    positive_type='evidence',
                    positive_dx_code=dx_code,
                    negative_text=neg_description,
                    negative_type='description',
                    negative_dx_code=neg_dx,
                    triplet_pattern='E-E-D'
                ))
                
                if len(triplets) >= max_count:
                    return triplets[:max_count]
        
        return triplets
    
    def _generate_E_D_E(self, max_count: int) -> List[TripletRecord]:
        """Evidence - Description (same DX) - Evidence (different DX)"""
        triplets = []
        
        for dx_code in self.all_dx_codes:
            evidences = self.evidence_by_dx[dx_code]
            description = self.descriptions_by_dx[dx_code]
            
            for evidence in evidences:
                # Negative evidence from different DX
                neg_dx = self._get_different_dx(dx_code)
                if not neg_dx:
                    continue
                    
                neg_evidence = random.choice(self.evidence_by_dx[neg_dx])
                
                triplets.append(TripletRecord(
                    anchor_text=evidence,
                    anchor_type='evidence',
                    anchor_dx_code=dx_code,
                    positive_text=description,
                    positive_type='description',
                    positive_dx_code=dx_code,
                    negative_text=neg_evidence,
                    negative_type='evidence',
                    negative_dx_code=neg_dx,
                    triplet_pattern='E-D-E'
                ))
                
                if len(triplets) >= max_count:
                    return triplets[:max_count]
        
        return triplets
    
    def _generate_E_D_D(self, max_count: int) -> List[TripletRecord]:
        """Evidence - Description (same DX) - Description (different DX)"""
        triplets = []
        
        for dx_code in self.all_dx_codes:
            evidences = self.evidence_by_dx[dx_code]
            description = self.descriptions_by_dx[dx_code]
            
            for evidence in evidences:
                # Negative description from different DX
                neg_dx = self._get_different_dx(dx_code)
                if not neg_dx:
                    continue
                    
                neg_description = self.descriptions_by_dx[neg_dx]
                
                triplets.append(TripletRecord(
                    anchor_text=evidence,
                    anchor_type='evidence',
                    anchor_dx_code=dx_code,
                    positive_text=description,
                    positive_type='description',
                    positive_dx_code=dx_code,
                    negative_text=neg_description,
                    negative_type='description',
                    negative_dx_code=neg_dx,
                    triplet_pattern='E-D-D'
                ))
                
                if len(triplets) >= max_count:
                    return triplets[:max_count]
        
        return triplets
    
    def _generate_D_E_E(self, max_count: int) -> List[TripletRecord]:
        """Description - Evidence (same DX) - Evidence (different DX)"""
        triplets = []
        
        for dx_code in self.all_dx_codes:
            evidences = self.evidence_by_dx[dx_code]
            description = self.descriptions_by_dx[dx_code]
            
            for evidence in evidences:
                # Negative evidence from different DX
                neg_dx = self._get_different_dx(dx_code)
                if not neg_dx:
                    continue
                    
                neg_evidence = random.choice(self.evidence_by_dx[neg_dx])
                
                triplets.append(TripletRecord(
                    anchor_text=description,
                    anchor_type='description',
                    anchor_dx_code=dx_code,
                    positive_text=evidence,
                    positive_type='evidence',
                    positive_dx_code=dx_code,
                    negative_text=neg_evidence,
                    negative_type='evidence',
                    negative_dx_code=neg_dx,
                    triplet_pattern='D-E-E'
                ))
                
                if len(triplets) >= max_count:
                    return triplets[:max_count]
        
        return triplets
    
    def _generate_D_E_D(self, max_count: int) -> List[TripletRecord]:
        """Description - Evidence (same DX) - Description (different DX)"""
        triplets = []
        
        for dx_code in self.all_dx_codes:
            evidences = self.evidence_by_dx[dx_code]
            description = self.descriptions_by_dx[dx_code]
            
            for evidence in evidences:
                # Negative description from different DX
                neg_dx = self._get_different_dx(dx_code)
                if not neg_dx:
                    continue
                    
                neg_description = self.descriptions_by_dx[neg_dx]
                
                triplets.append(TripletRecord(
                    anchor_text=description,
                    anchor_type='description',
                    anchor_dx_code=dx_code,
                    positive_text=evidence,
                    positive_type='evidence',
                    positive_dx_code=dx_code,
                    negative_text=neg_description,
                    negative_type='description',
                    negative_dx_code=neg_dx,
                    triplet_pattern='D-E-D'
                ))
                
                if len(triplets) >= max_count:
                    return triplets[:max_count]
        
        return triplets
    
    def _generate_D_D_E(self, max_count: int) -> List[TripletRecord]:
        """Description - Description (same) - Evidence (different DX)"""
        triplets = []
        
        for dx_code in self.all_dx_codes:
            description = self.descriptions_by_dx[dx_code]
            
            # Negative evidence from different DX
            neg_dx = self._get_different_dx(dx_code)
            if not neg_dx:
                continue
                
            neg_evidence = random.choice(self.evidence_by_dx[neg_dx])
            
            # For D-D, positive is the same description
            triplets.append(TripletRecord(
                anchor_text=description,
                anchor_type='description',
                anchor_dx_code=dx_code,
                positive_text=description,  # Same description
                positive_type='description',
                positive_dx_code=dx_code,
                negative_text=neg_evidence,
                negative_type='evidence',
                negative_dx_code=neg_dx,
                triplet_pattern='D-D-E'
            ))
            
            if len(triplets) >= max_count:
                return triplets[:max_count]
        
        # If we need more, generate with augmented descriptions
        while len(triplets) < max_count:
            dx_code = random.choice(self.all_dx_codes)
            description = self.descriptions_by_dx[dx_code]
            
            neg_dx = self._get_different_dx(dx_code)
            if not neg_dx:
                continue
                
            neg_evidence = random.choice(self.evidence_by_dx[neg_dx])
            
            triplets.append(TripletRecord(
                anchor_text=description,
                anchor_type='description',
                anchor_dx_code=dx_code,
                positive_text=description,
                positive_type='description',
                positive_dx_code=dx_code,
                negative_text=neg_evidence,
                negative_type='evidence',
                negative_dx_code=neg_dx,
                triplet_pattern='D-D-E'
            ))
        
        return triplets[:max_count]
    
    def _generate_D_D_D(self, max_count: int) -> List[TripletRecord]:
        """Description - Description (same) - Description (different)"""
        triplets = []
        
        for dx_code in self.all_dx_codes:
            description = self.descriptions_by_dx[dx_code]
            
            # Get multiple different DX codes for negatives
            other_dx_codes = [dx for dx in self.all_dx_codes if dx != dx_code]
            
            for neg_dx in random.sample(other_dx_codes, min(10, len(other_dx_codes))):
                neg_description = self.descriptions_by_dx[neg_dx]
                
                triplets.append(TripletRecord(
                    anchor_text=description,
                    anchor_type='description',
                    anchor_dx_code=dx_code,
                    positive_text=description,  # Same description
                    positive_type='description',
                    positive_dx_code=dx_code,
                    negative_text=neg_description,
                    negative_type='description',
                    negative_dx_code=neg_dx,
                    triplet_pattern='D-D-D'
                ))
                
                if len(triplets) >= max_count:
                    return triplets[:max_count]
        
        return triplets
    
    def _get_different_dx(self, dx_code: str) -> Optional[str]:
        """Get a different DX code"""
        other_codes = [dx for dx in self.all_dx_codes if dx != dx_code]
        return random.choice(other_codes) if other_codes else None
    
    def save_triplets(self, triplets: List[TripletRecord], output_file: str):
        """Save triplets to JSONL file"""
        
        with open(output_file, 'w') as f:
            for triplet in triplets:
                record = {
                    'anchor': {
                        'text': triplet.anchor_text,
                        'type': triplet.anchor_type,
                        'dx_code': triplet.anchor_dx_code
                    },
                    'positive': {
                        'text': triplet.positive_text,
                        'type': triplet.positive_type,
                        'dx_code': triplet.positive_dx_code
                    },
                    'negative': {
                        'text': triplet.negative_text,
                        'type': triplet.negative_type,
                        'dx_code': triplet.negative_dx_code
                    },
                    'pattern': triplet.triplet_pattern
                }
                f.write(json.dumps(record) + '\n')
        
        self.logger.info(f"Saved {len(triplets)} triplets to {output_file}")
    
    def get_statistics(self, triplets: List[TripletRecord]) -> Dict:
        """Get statistics about generated triplets"""
        
        stats = {
            'total': len(triplets),
            'by_pattern': defaultdict(int),
            'unique_dx_codes': set(),
            'unique_evidences': set(),
            'unique_descriptions': set()
        }
        
        for triplet in triplets:
            stats['by_pattern'][triplet.triplet_pattern] += 1
            
            # Collect unique items
            stats['unique_dx_codes'].add(triplet.anchor_dx_code)
            stats['unique_dx_codes'].add(triplet.positive_dx_code)
            stats['unique_dx_codes'].add(triplet.negative_dx_code)
            
            for item in [triplet.anchor_text, triplet.positive_text, triplet.negative_text]:
                if triplet.anchor_type == 'evidence':
                    stats['unique_evidences'].add(triplet.anchor_text)
                else:
                    stats['unique_descriptions'].add(triplet.anchor_text)
        
        # Convert sets to counts
        stats['unique_dx_codes'] = len(stats['unique_dx_codes'])
        stats['unique_evidences'] = len(stats['unique_evidences'])
        stats['unique_descriptions'] = len(stats['unique_descriptions'])
        
        return stats


def main():
    """Example usage - integrate with your data loading code"""
    
    # Configure logging
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    
    # Initialize generator
    generator = HierarchicalTripletGenerator(
        max_triplets_per_pattern=10000,
        sampling_ratios={
            'E-E-E': 0.25,  # Focus on evidence similarity
            'E-E-D': 0.10,
            'E-D-E': 0.15,  # Important: evidence to description mapping
            'E-D-D': 0.15,  # Important: evidence to description mapping
            'D-E-E': 0.10,
            'D-E-D': 0.05,
            'D-D-E': 0.05,
            'D-D-D': 0.10,
            'D-E-D': 0.05,
        }
    )
    
    # TODO: Replace with your data loading code
    # evidence_records = load_your_evidence_data()
    # generator.prepare_data(evidence_records)
    
    # Generate triplets
    # triplets = generator.generate_all_triplets()
    
    # Get statistics
    # stats = generator.get_statistics(triplets)
    # print("\nTriplet Generation Statistics:")
    # print(f"Total triplets: {stats['total']:,}")
    # print(f"Unique DX codes: {stats['unique_dx_codes']}")
    # print(f"Unique evidences: {stats['unique_evidences']}")
    # print(f"Unique descriptions: {stats['unique_descriptions']}")
    # print("\nBy pattern:")
    # for pattern, count in sorted(stats['by_pattern'].items()):
    #     print(f"  {pattern}: {count:,}")
    
    # Save triplets
    # generator.save_triplets(triplets, 'hierarchical_triplets.jsonl')
    
    print("\nReady to integrate with your data loading code!")


if __name__ == "__main__":
    main()
