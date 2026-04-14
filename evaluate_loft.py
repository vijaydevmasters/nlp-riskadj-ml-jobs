"""
DX-Focused Evaluation: Measures ability to retrieve correct diagnosis codes
This is the most clinically relevant metric for medical retrieval systems
"""

import json
import logging
import numpy as np
from collections import defaultdict
import argparse
from tqdm import tqdm
import torch
from transformers import AutoModel, AutoTokenizer
from peft import PeftModel


class EmbeddingGenerator:
    """Generate embeddings using LoFT-trained model"""
    
    def __init__(self, checkpoint_path: str, device: str = 'cuda'):
        self.checkpoint_path = checkpoint_path
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.tokenizer = None
        
    def initialize(self):
        """Load model and tokenizer"""
        logging.info(f"Loading model from {self.checkpoint_path}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.checkpoint_path,
            trust_remote_code=True
        )
        
        base_model = AutoModel.from_pretrained(
            "thomas-sounack/BioClinical-ModernBERT-large",
            trust_remote_code=True,
            torch_dtype=torch.float16 if self.device.type == 'cuda' else torch.float32
        )
        
        self.model = PeftModel.from_pretrained(base_model, self.checkpoint_path)
        self.model = self.model.merge_and_unload()
        self.model.to(self.device)
        self.model.eval()
        
        logging.info("Model loaded successfully")
    
    def embed_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Generate embeddings for multiple texts"""
        embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            
            inputs = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors='pt'
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                
                # Mean pooling
                token_embeddings = outputs.last_hidden_state
                attention_mask = inputs['attention_mask']
                input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
                
                sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
                sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
                embeddings_batch = sum_embeddings / sum_mask
                
                # L2 normalize
                embeddings_batch = torch.nn.functional.normalize(embeddings_batch, p=2, dim=1)
                embeddings.append(embeddings_batch.cpu().numpy())
        
        return np.vstack(embeddings)


def load_dx_retrieval_data(test_file: str) -> tuple[dict, dict]:
    """Load and organize data specifically for DX retrieval evaluation"""
    
    dx_texts = defaultdict(set)  # Unique texts per DX
    dx_metadata = defaultdict(list)  # Full metadata per DX
    
    with open(test_file, 'r') as f:
        for line in f:
            if line.strip():
                triplet = json.loads(line)
                
                for role in ['anchor', 'positive', 'negative']:
                    item = triplet[role]
                    dx_code = item['dx_code']
                    text = item['text']
                    
                    dx_texts[dx_code].add(text)
                    dx_metadata[dx_code].append({
                        'text': text,
                        'evidence_id': item.get('evidence_id', ''),
                        'window_type': item.get('window_type', 'unknown'),
                        'role': role
                    })
    
    # Convert sets to lists
    dx_texts = {dx: list(texts) for dx, texts in dx_texts.items()}
    
    logging.info(f"Loaded {sum(len(texts) for texts in dx_texts.values())} unique texts")
    logging.info(f"Covering {len(dx_texts)} unique DX codes")
    
    # Statistics
    dx_counts = [(dx, len(texts)) for dx, texts in dx_texts.items()]
    dx_counts.sort(key=lambda x: x[1], reverse=True)
    
    logging.info("\nTop 10 DX codes by frequency:")
    for dx, count in dx_counts[:10]:
        logging.info(f"  {dx}: {count} unique texts")
    
    return dx_texts, dx_metadata


def evaluate_dx_retrieval_comprehensive(generator: EmbeddingGenerator, 
                                       dx_texts: dict, 
                                       num_queries_per_dx: int = 2,
                                       min_texts_per_dx: int = 3) -> dict:
    """
    Comprehensive DX retrieval evaluation
    For each DX code, use some texts as queries and test if we retrieve other texts with same DX
    """
    
    logging.info("\n" + "="*60)
    logging.info("DX CODE RETRIEVAL EVALUATION")
    logging.info("="*60)
    
    # Filter DX codes with enough examples
    valid_dx_codes = [dx for dx, texts in dx_texts.items() 
                      if len(texts) >= min_texts_per_dx]
    
    logging.info(f"Testing on {len(valid_dx_codes)} DX codes with {min_texts_per_dx}+ examples")
    
    # Build retrieval corpus (all texts from valid DX codes)
    corpus_texts = []
    corpus_dx = []
    corpus_indices = {}  # Track where each DX's texts are in corpus
    
    for dx in valid_dx_codes:
        start_idx = len(corpus_texts)
        texts = dx_texts[dx]
        corpus_texts.extend(texts)
        corpus_dx.extend([dx] * len(texts))
        corpus_indices[dx] = (start_idx, start_idx + len(texts))
    
    logging.info(f"Building embeddings for {len(corpus_texts)} documents...")
    corpus_embeddings = generator.embed_texts(corpus_texts, batch_size=64)
    
    # Evaluation metrics
    metrics_by_k = {k: {'recalls': [], 'precisions': [], 'maps': []} 
                   for k in [1, 3, 5, 10, 20]}
    dx_performance = {}  # Per-DX performance
    
    # Test each DX code
    for dx in tqdm(valid_dx_codes, desc="Testing DX codes"):
        texts = dx_texts[dx]
        
        # Use first N texts as queries, rest as retrieval targets
        num_queries = min(num_queries_per_dx, len(texts) // 2)
        if num_queries < 1:
            continue
        
        query_texts = texts[:num_queries]
        dx_recalls = {k: [] for k in metrics_by_k.keys()}
        dx_precisions = {k: [] for k in metrics_by_k.keys()}
        dx_aps = []  # Average precision scores
        
        for query_text in query_texts:
            # Get query embedding
            query_emb = generator.embed_texts([query_text])[0]
            
            # Compute similarities
            similarities = np.dot(corpus_embeddings, query_emb)
            top_indices = np.argsort(similarities)[::-1]
            
            # Get retrieved DX codes (excluding query itself)
            retrieved_dx = []
            retrieved_texts = []
            for idx in top_indices:
                if corpus_texts[idx] != query_text:  # Exclude self
                    retrieved_dx.append(corpus_dx[idx])
                    retrieved_texts.append(corpus_texts[idx])
                    if len(retrieved_dx) >= 100:  # Evaluate up to top 100
                        break
            
            # Calculate metrics at different k values
            for k in metrics_by_k.keys():
                top_k_dx = retrieved_dx[:k]
                
                # Recall@k: Did we retrieve at least one correct DX?
                recall = 1 if dx in top_k_dx else 0
                dx_recalls[k].append(recall)
                
                # Precision@k: What fraction of top-k are correct DX?
                precision = sum(1 for d in top_k_dx if d == dx) / k
                dx_precisions[k].append(precision)
            
            # Average Precision (AP) for this query
            precisions_at_recall = []
            relevant_found = 0
            for i, retrieved in enumerate(retrieved_dx[:50]):  # AP up to 50
                if retrieved == dx:
                    relevant_found += 1
                    precision_at_i = relevant_found / (i + 1)
                    precisions_at_recall.append(precision_at_i)
            
            ap = np.mean(precisions_at_recall) if precisions_at_recall else 0
            dx_aps.append(ap)
        
        # Store per-DX metrics
        dx_performance[dx] = {
            'num_queries': num_queries,
            'num_corpus_texts': len(texts),
            'recall@5': np.mean(dx_recalls[5]),
            'precision@5': np.mean(dx_precisions[5]),
            'map': np.mean(dx_aps)
        }
        
        # Aggregate metrics
        for k in metrics_by_k.keys():
            metrics_by_k[k]['recalls'].extend(dx_recalls[k])
            metrics_by_k[k]['precisions'].extend(dx_precisions[k])
        
        for ap in dx_aps:
            metrics_by_k[5]['maps'].append(ap)  # Store MAP with k=5
    
    # Calculate overall metrics
    results = {}
    
    logging.info("\n" + "="*40)
    logging.info("OVERALL DX RETRIEVAL METRICS")
    logging.info("="*40)
    
    for k in [1, 3, 5, 10, 20]:
        recall = np.mean(metrics_by_k[k]['recalls'])
        precision = np.mean(metrics_by_k[k]['precisions'])
        
        results[f'dx_recall@{k}'] = recall
        results[f'dx_precision@{k}'] = precision
        
        logging.info(f"@{k:2d}: Recall={recall:.1%}, Precision={precision:.1%}")
    
    # Mean Average Precision
    overall_map = np.mean(metrics_by_k[5]['maps'])
    results['dx_map'] = overall_map
    logging.info(f"\nMean Average Precision (MAP): {overall_map:.3f}")
    
    # Analyze performance by DX frequency
    logging.info("\n" + "="*40)
    logging.info("PERFORMANCE BY DX FREQUENCY")
    logging.info("="*40)
    
    # Group DX codes by frequency
    frequent_dx = [dx for dx in dx_performance.keys() 
                   if dx_performance[dx]['num_corpus_texts'] >= 20]
    medium_dx = [dx for dx in dx_performance.keys() 
                 if 10 <= dx_performance[dx]['num_corpus_texts'] < 20]
    rare_dx = [dx for dx in dx_performance.keys() 
               if dx_performance[dx]['num_corpus_texts'] < 10]
    
    for group_name, group_dx in [("Frequent (20+)", frequent_dx), 
                                  ("Medium (10-19)", medium_dx),
                                  ("Rare (<10)", rare_dx)]:
        if group_dx:
            group_recall = np.mean([dx_performance[dx]['recall@5'] for dx in group_dx])
            group_precision = np.mean([dx_performance[dx]['precision@5'] for dx in group_dx])
            logging.info(f"{group_name:15s}: R@5={group_recall:.1%}, P@5={group_precision:.1%} (n={len(group_dx)})")
            
            results[f'{group_name.split()[0].lower()}_dx_recall@5'] = group_recall
            results[f'{group_name.split()[0].lower()}_dx_precision@5'] = group_precision
    
    # Find best and worst performing DX codes
    dx_by_recall = sorted(dx_performance.items(), 
                         key=lambda x: x[1]['recall@5'], 
                         reverse=True)
    
    logging.info("\n" + "="*40)
    logging.info("BEST PERFORMING DX CODES")
    logging.info("="*40)
    for dx, metrics in dx_by_recall[:5]:
        logging.info(f"{dx}: R@5={metrics['recall@5']:.1%}, "
                    f"P@5={metrics['precision@5']:.1%}, "
                    f"n={metrics['num_corpus_texts']}")
    
    logging.info("\n" + "="*40)
    logging.info("WORST PERFORMING DX CODES")
    logging.info("="*40)
    for dx, metrics in dx_by_recall[-5:]:
        logging.info(f"{dx}: R@5={metrics['recall@5']:.1%}, "
                    f"P@5={metrics['precision@5']:.1%}, "
                    f"n={metrics['num_corpus_texts']}")
    
    results['dx_performance'] = dx_performance
    results['total_dx_tested'] = len(valid_dx_codes)
    results['total_queries'] = sum(m['num_queries'] for m in dx_performance.values())
    
    return results


def evaluate_clinical_relevance(generator: EmbeddingGenerator,
                               dx_texts: dict,
                               dx_metadata: dict) -> dict:
    """
    Test clinical relevance: When retrieving for a DX, how many of top results are clinically relevant?
    (Same DX or related DX codes)
    """
    
    logging.info("\n" + "="*60)
    logging.info("CLINICAL RELEVANCE EVALUATION")
    logging.info("="*60)
    
    # Define related DX groups (example - you'd expand this based on your codes)
    dx_families = {
        'diabetes': ['E11', 'E10', 'E13', 'E14'],  # Diabetes types
        'hypertension': ['I10', 'I11', 'I12', 'I13', 'I15'],  # Hypertensive diseases
        'heart_failure': ['I50', 'I51'],
        'pneumonia': ['J12', 'J13', 'J14', 'J15', 'J16', 'J17', 'J18'],
        # Add more based on your DX codes
    }
    
    # Reverse mapping
    dx_to_family = {}
    for family, codes in dx_families.items():
        for code in codes:
            dx_to_family[code] = family
    
    # Test retrieval with clinical relevance
    test_dx = [dx for dx in dx_texts.keys() if len(dx_texts[dx]) >= 5][:20]
    
    clinically_relevant_at_5 = []
    clinically_relevant_at_10 = []
    
    for dx in test_dx:
        query_text = dx_texts[dx][0]
        query_emb = generator.embed_texts([query_text])[0]
        
        # Build small corpus for this test
        corpus_texts = []
        corpus_dx = []
        for other_dx in test_dx:
            corpus_texts.extend(dx_texts[other_dx][:5])
            corpus_dx.extend([other_dx] * min(5, len(dx_texts[other_dx])))
        
        corpus_embeddings = generator.embed_texts(corpus_texts)
        
        # Retrieve
        similarities = np.dot(corpus_embeddings, query_emb)
        top_indices = np.argsort(similarities)[::-1]
        
        # Check clinical relevance
        relevant_at_5 = 0
        relevant_at_10 = 0
        
        for i, idx in enumerate(top_indices[:10]):
            if corpus_texts[idx] == query_text:
                continue
            
            retrieved_dx = corpus_dx[idx]
            
            # Check if clinically relevant
            is_relevant = (
                retrieved_dx == dx or  # Same DX
                (dx in dx_to_family and retrieved_dx in dx_to_family and 
                 dx_to_family[dx] == dx_to_family[retrieved_dx])  # Same family
            )
            
            if i < 5 and is_relevant:
                relevant_at_5 += 1
            if i < 10 and is_relevant:
                relevant_at_10 += 1
        
        clinically_relevant_at_5.append(relevant_at_5 / 5)
        clinically_relevant_at_10.append(relevant_at_10 / 10)
    
    results = {
        'clinical_relevance@5': np.mean(clinically_relevant_at_5),
        'clinical_relevance@10': np.mean(clinically_relevant_at_10)
    }
    
    logging.info(f"Clinical Relevance @5: {results['clinical_relevance@5']:.1%}")
    logging.info(f"Clinical Relevance @10: {results['clinical_relevance@10']:.1%}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='DX-Focused Evaluation for Clinical Retrieval')
    parser.add_argument('--test-file', required=True, help='Test triplets JSONL')
    parser.add_argument('--checkpoint', required=True, help='Model checkpoint')
    parser.add_argument('--output', default='dx_evaluation_results.json')
    
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(message)s',
        datefmt='%H:%M:%S'
    )
    
    logging.info("="*60)
    logging.info("DX-FOCUSED CLINICAL RETRIEVAL EVALUATION")
    logging.info("="*60)
    
    # Load model
    generator = EmbeddingGenerator(args.checkpoint)
    generator.initialize()
    
    # Load data
    dx_texts, dx_metadata = load_dx_retrieval_data(args.test_file)
    
    # Run comprehensive DX evaluation
    all_results = evaluate_dx_retrieval_comprehensive(generator, dx_texts)
    
    # Add clinical relevance test
    clinical_results = evaluate_clinical_relevance(generator, dx_texts, dx_metadata)
    all_results.update(clinical_results)
    
    # Summary
    logging.info("\n" + "="*60)
    logging.info("CLINICAL DEPLOYMENT READINESS")
    logging.info("="*60)
    
    dx_r5 = all_results['dx_recall@5']
    dx_p5 = all_results['dx_precision@5']
    dx_map = all_results['dx_map']
    
    if dx_r5 > 0.7:
        logging.info(f"✅ DX Recall@5: {dx_r5:.1%} - EXCELLENT")
    elif dx_r5 > 0.5:
        logging.info(f"✅ DX Recall@5: {dx_r5:.1%} - GOOD")
    else:
        logging.info(f"⚠️  DX Recall@5: {dx_r5:.1%} - NEEDS IMPROVEMENT")
    
    if dx_p5 > 0.5:
        logging.info(f"✅ DX Precision@5: {dx_p5:.1%} - EXCELLENT")
    elif dx_p5 > 0.3:
        logging.info(f"✅ DX Precision@5: {dx_p5:.1%} - GOOD")
    else:
        logging.info(f"⚠️  DX Precision@5: {dx_p5:.1%} - NEEDS IMPROVEMENT")
    
    if dx_map > 0.5:
        logging.info(f"✅ Mean Average Precision: {dx_map:.3f} - EXCELLENT")
    elif dx_map > 0.3:
        logging.info(f"✅ Mean Average Precision: {dx_map:.3f} - GOOD")
    else:
        logging.info(f"⚠️  Mean Average Precision: {dx_map:.3f} - NEEDS IMPROVEMENT")
    
    # Clinical readiness assessment
    if dx_r5 > 0.5 and dx_p5 > 0.3:
        logging.info("\n🎯 MODEL IS READY FOR CLINICAL DEPLOYMENT")
        logging.info("The model can reliably retrieve documents with matching DX codes")
    else:
        logging.info("\n⚠️  MODEL NEEDS MORE TRAINING FOR CLINICAL USE")
        logging.info("Consider training with more DX-focused hard negatives")
    
    # Save detailed results
    # Convert numpy types to Python types for JSON serialization
    def convert_to_serializable(obj):
        """Convert numpy types to Python types"""
        import numpy as np
        if isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {key: convert_to_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        return obj
    
    # Remove non-serializable data and convert types
    save_results = {k: convert_to_serializable(v) for k, v in all_results.items() 
                   if k != 'dx_performance'}  # dx_performance is too detailed
    
    save_results['summary'] = {
        'dx_recall@5': float(dx_r5),
        'dx_precision@5': float(dx_p5),
        'dx_map': float(dx_map),
        'clinical_ready': bool(dx_r5 > 0.5 and dx_p5 > 0.3),
        'total_dx_tested': int(all_results['total_dx_tested']),
        'total_queries': int(all_results['total_queries'])
    }
    
    with open(args.output, 'w') as f:
        json.dump(save_results, f, indent=2)
    
    logging.info(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
