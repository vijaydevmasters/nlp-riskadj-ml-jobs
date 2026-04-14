"""
ML Statistics Services

Service-oriented architecture for collecting and reporting ML training statistics.
FIXED: Proper coverage rate computation matching old implementation
"""

import json
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Set


@dataclass
class ProcessingStats:
    """Processing statistics data model"""
    charts_processed: int = 0
    training_examples: int = 0


@dataclass 
class BIOLabelStats:
    """BIO label distribution data model"""
    labels: Dict[str, int] = field(default_factory=lambda: {'O': 0, 'B-EVIDENCE': 0, 'I-EVIDENCE': 0})
    
    def get_total_tokens(self) -> int:
        return sum(self.labels.values())
    
    def get_evidence_ratio(self) -> float:
        total = self.get_total_tokens()
        return (self.labels['B-EVIDENCE'] + self.labels['I-EVIDENCE']) / total if total > 0 else 0.0


@dataclass
class SequenceQualityStats:
    """Sequence quality statistics data model"""
    sequence_lengths: List[int] = field(default_factory=list)
    sequences_too_long: int = 0
    
    def get_avg_length(self) -> float:
        return sum(self.sequence_lengths) / len(self.sequence_lengths) if self.sequence_lengths else 0.0
    
    def get_max_length(self) -> int:
        return max(self.sequence_lengths) if self.sequence_lengths else 0


@dataclass
class CoverageStats:
    """Evidence coverage statistics data model"""
    unique_evidence_seen: Set[str] = field(default_factory=set)
    unique_evidence_mapped: Set[str] = field(default_factory=set)
    
    def get_coverage_rate(self) -> float:
        if not self.unique_evidence_seen:
            return 0.0
        return len(self.unique_evidence_mapped) / len(self.unique_evidence_seen)


@dataclass
class TripletStats:
    """Triplet statistics data model"""
    triplet_pairs: int = 0
    unique_dx_codes: Set[str] = field(default_factory=set)


class ProcessingStatisticsCollector:
    """Service for collecting processing statistics"""
    
    def __init__(self):
        self.stats = ProcessingStats()
        self.logger = logging.getLogger(__name__)
    
    def increment_charts_processed(self) -> None:
        """Increment charts processed count"""
        self.stats.charts_processed += 1
    
    def increment_training_examples(self) -> None:
        """Increment training examples count"""
        self.stats.training_examples += 1
    
    def get_stats(self) -> ProcessingStats:
        """Get processing statistics"""
        return self.stats


class BIOLabelStatisticsCollector:
    """Service for collecting BIO label statistics"""
    
    def __init__(self):
        self.stats = BIOLabelStats()
        self.logger = logging.getLogger(__name__)
    
    def add_bio_labels(self, bio_labels: List[str]) -> None:
        """Add BIO labels from training example"""
        for label in bio_labels:
            if label in self.stats.labels:
                self.stats.labels[label] += 1
    
    def merge_label_counts(self, label_counts: Dict[str, int]) -> None:
        """Merge label counts from worker"""
        for label, count in label_counts.items():
            if label in self.stats.labels:
                self.stats.labels[label] += count
    
    def get_stats(self) -> BIOLabelStats:
        """Get BIO label statistics"""
        return self.stats


class SequenceQualityCollector:
    """Service for collecting sequence quality statistics"""
    
    def __init__(self):
        self.stats = SequenceQualityStats()
        self.logger = logging.getLogger(__name__)
    
    def add_sequence_length(self, sequence_length: int) -> None:
        """Add sequence length"""
        self.stats.sequence_lengths.append(sequence_length)
        if sequence_length > 512:
            self.stats.sequences_too_long += 1
    
    def merge_sequence_lengths(self, sequence_lengths: List[int], sequences_too_long: int) -> None:
        """Merge sequence lengths from worker"""
        self.stats.sequence_lengths.extend(sequence_lengths)
        self.stats.sequences_too_long += sequences_too_long
    
    def get_stats(self) -> SequenceQualityStats:
        """Get sequence quality statistics"""
        return self.stats


class CoverageStatisticsCollector:
    """Service for collecting evidence coverage statistics"""
    
    def __init__(self):
        self.stats = CoverageStats()
        self.logger = logging.getLogger(__name__)
    
    def record_evidence_seen(self, evidence_id: str) -> None:
        """Record evidence as seen"""
        self.stats.unique_evidence_seen.add(evidence_id)
    
    def record_evidence_mapped(self, evidence_id: str) -> None:
        """Record evidence as mapped"""
        self.stats.unique_evidence_mapped.add(evidence_id)
    
    def merge_coverage_sets(self, evidence_seen_list: List[str], evidence_mapped_list: List[str]) -> None:
        """Merge coverage sets from worker - FIXED to handle lists properly"""
        # Convert lists to sets and update
        if evidence_seen_list:
            self.stats.unique_evidence_seen.update(set(evidence_seen_list))
        if evidence_mapped_list:
            self.stats.unique_evidence_mapped.update(set(evidence_mapped_list))
    
    def get_stats(self) -> CoverageStats:
        """Get coverage statistics"""
        return self.stats


class TripletStatisticsCollector:
    """Service for collecting triplet statistics"""
    
    def __init__(self):
        self.stats = TripletStats()
        self.logger = logging.getLogger(__name__)
    
    def add_triplet_pair(self, dx_code: str) -> None:
        """Add triplet pair statistics"""
        self.stats.triplet_pairs += 1
        self.stats.unique_dx_codes.add(dx_code)
    
    def merge_triplet_stats(self, triplet_pairs: int, unique_dx_codes_list: List[str]) -> None:
        """Merge triplet statistics from worker - FIXED to handle lists"""
        self.stats.triplet_pairs += triplet_pairs
        if unique_dx_codes_list:
            self.stats.unique_dx_codes.update(set(unique_dx_codes_list))
    
    def get_stats(self) -> TripletStats:
        """Get triplet statistics"""
        return self.stats


class WorkerStatisticsAggregator:
    """Service for aggregating worker statistics"""
    
    def __init__(self, 
                 processing_collector: ProcessingStatisticsCollector,
                 bio_collector: BIOLabelStatisticsCollector,
                 sequence_collector: SequenceQualityCollector,
                 coverage_collector: CoverageStatisticsCollector,
                 triplet_collector: TripletStatisticsCollector):
        self.processing_collector = processing_collector
        self.bio_collector = bio_collector
        self.sequence_collector = sequence_collector
        self.coverage_collector = coverage_collector
        self.triplet_collector = triplet_collector
        self.logger = logging.getLogger(__name__)
    
    def merge_worker_stats(self, worker_stats: Dict) -> None:
        """Merge comprehensive statistics from worker - FIXED"""
        
        # Processing stats
        self.processing_collector.stats.charts_processed += worker_stats.get('charts_processed', 0)
        self.processing_collector.stats.training_examples += worker_stats.get('training_examples', 0)
        
        # BIO label stats
        bio_labels_data = worker_stats.get('bio_labels', {})
        self.bio_collector.merge_label_counts(bio_labels_data)
        
        # Sequence quality stats
        sequence_lengths = worker_stats.get('sequence_lengths', [])
        sequences_too_long = worker_stats.get('sequences_too_long', 0)
        self.sequence_collector.merge_sequence_lengths(sequence_lengths, sequences_too_long)
        
        # Coverage stats - FIXED: Use empty lists as defaults, not sets
        evidence_seen = worker_stats.get('unique_evidence_seen', [])
        evidence_mapped = worker_stats.get('unique_evidence_mapped', [])
        self.coverage_collector.merge_coverage_sets(evidence_seen, evidence_mapped)
        
        # Triplet stats - FIXED: Handle list properly
        triplet_pairs = worker_stats.get('triplet_pairs', 0)
        unique_dx_codes = worker_stats.get('unique_dx_codes', [])
        self.triplet_collector.merge_triplet_stats(triplet_pairs, unique_dx_codes)


class StatisticsSummaryGenerator:
    """Service for generating statistics summaries"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def generate_summary_data(self, 
                            processing_stats: ProcessingStats,
                            bio_stats: BIOLabelStats,
                            sequence_stats: SequenceQualityStats,
                            coverage_stats: CoverageStats,
                            triplet_stats: TripletStats) -> Dict:
        """Generate comprehensive summary data"""
        
        sentences_with_evidence = bio_stats.labels['B-EVIDENCE']
        total_sentences = len(sequence_stats.sequence_lengths)
        
        return {
            'processing': {
                'charts_processed': processing_stats.charts_processed,
                'training_examples': processing_stats.training_examples,
                'evidence_coverage': coverage_stats.get_coverage_rate(),
                'sentence_evidence_rate': sentences_with_evidence / total_sentences if total_sentences > 0 else 0
            },
            'bio_labels': {
                'total_tokens': bio_stats.get_total_tokens(),
                'labels': bio_stats.labels,
                'evidence_ratio': bio_stats.get_evidence_ratio()
            },
            'sequence_quality': {
                'total_sequences': total_sentences,
                'avg_length': sequence_stats.get_avg_length(),
                'max_length': sequence_stats.get_max_length(),
                'sequences_too_long': sequence_stats.sequences_too_long
            },
            'coverage': {
                'coverage_rate': coverage_stats.get_coverage_rate(),
                'evidence_mapped': len(coverage_stats.unique_evidence_mapped),
                'evidence_total': len(coverage_stats.unique_evidence_seen)
            },
            'triplets': {
                'triplet_pairs': triplet_stats.triplet_pairs,
                'unique_dx_codes': len(triplet_stats.unique_dx_codes)
            }
        }


class StatisticsReporter:
    """Service for generating reports from statistics"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def print_comprehensive_summary(self, summary_data: Dict) -> None:
        """Print comprehensive summary"""
        
        processing = summary_data['processing']
        bio_labels = summary_data['bio_labels']
        sequence_quality = summary_data['sequence_quality']
        coverage = summary_data['coverage']
        triplets = summary_data['triplets']
        
        self.logger.info("\n✅ Dataset Generation Complete!")
        self.logger.info("📊 ML Training Statistics:")
        self.logger.info(f"   Charts processed: {processing['charts_processed']:,}")
        self.logger.info(f"   Training examples: {processing['training_examples']:,}")
        
        # Evidence coverage
        self.logger.info("\n🎯 Evidence Coverage:")
        self.logger.info(f"   Coverage rate: {coverage['coverage_rate']:.1%}")
        self.logger.info(f"   Evidence mapped: {coverage['evidence_mapped']:,}")
        self.logger.info(f"   Evidence total: {coverage['evidence_total']:,}")
        self.logger.info(f"   Sentence evidence rate: {processing['sentence_evidence_rate']:.1%}")
        
        # BIO labels
        self.logger.info("\n🏷️  BIO Labels:")
        self.logger.info(f"   Total tokens: {bio_labels['total_tokens']:,}")
        for label, count in bio_labels['labels'].items():
            percentage = count / bio_labels['total_tokens'] if bio_labels['total_tokens'] > 0 else 0
            self.logger.info(f"   {label}: {percentage:.1%}")
        self.logger.info(f"   Evidence ratio: {bio_labels['evidence_ratio']:.1%}")
        
        # Sequence quality
        self.logger.info("\n📏 Sequence Quality:")
        self.logger.info(f"   Total sequences: {sequence_quality['total_sequences']:,}")
        self.logger.info(f"   Average length: {sequence_quality['avg_length']:.1f} tokens")
        self.logger.info(f"   Max length: {sequence_quality['max_length']:,} tokens")
        self.logger.info(f"   Sequences >512 tokens: {sequence_quality['sequences_too_long']:,}")
        
        # Triplets
        self.logger.info("\n🔗 Triplets:")
        self.logger.info(f"   Triplet pairs: {triplets['triplet_pairs']:,}")
        self.logger.info(f"   Unique diagnosis codes: {triplets['unique_dx_codes']:,}")
        
        # Quality insights
        self.logger.info("\n💡 Quality:")
        if sequence_quality['sequences_too_long'] > 0:
            self.logger.info(f"   ⚠️  {sequence_quality['sequences_too_long']} sequences exceed BERT limit")
        else:
            self.logger.info("   ✅ All sequences BERT compatible")
    
    def export_summary_json(self, summary_data: Dict, filepath: str) -> None:
        """Export summary to JSON file"""
        with open(filepath, 'w') as f:
            json.dump(summary_data, f, indent=2)
        self.logger.info(f"📁 Statistics exported to: {filepath}")


class TrainingExampleStatisticsTracker:
    """Service for tracking individual training example statistics"""
    
    def __init__(self,
                 bio_collector: BIOLabelStatisticsCollector,
                 sequence_collector: SequenceQualityCollector,
                 coverage_collector: CoverageStatisticsCollector):
        self.bio_collector = bio_collector
        self.sequence_collector = sequence_collector
        self.coverage_collector = coverage_collector
        self.logger = logging.getLogger(__name__)
    
    def track_training_example(self, bio_labels: List[str], sequence_length: int, 
                             evidence_id: str = None, has_evidence: bool = False) -> None:
        """Track statistics for single training example"""
        
        # Track BIO labels
        self.bio_collector.add_bio_labels(bio_labels)
        
        # Track sequence quality
        self.sequence_collector.add_sequence_length(sequence_length)
        
        # Track evidence coverage
        if evidence_id:
            self.coverage_collector.record_evidence_seen(evidence_id)
            if has_evidence:
                self.coverage_collector.record_evidence_mapped(evidence_id)


class MLStatistics:
    """Main ML statistics orchestrator"""
    
    def __init__(self):
        # Initialize all collectors
        self.processing_collector = ProcessingStatisticsCollector()
        self.bio_collector = BIOLabelStatisticsCollector()
        self.sequence_collector = SequenceQualityCollector()
        self.coverage_collector = CoverageStatisticsCollector()
        self.triplet_collector = TripletStatisticsCollector()
        
        # Initialize services
        self.worker_aggregator = WorkerStatisticsAggregator(
            self.processing_collector, self.bio_collector, self.sequence_collector,
            self.coverage_collector, self.triplet_collector
        )
        
        self.training_tracker = TrainingExampleStatisticsTracker(
            self.bio_collector, self.sequence_collector, self.coverage_collector
        )
        
        self.summary_generator = StatisticsSummaryGenerator()
        self.reporter = StatisticsReporter()
        self.logger = logging.getLogger(__name__)
    
    def add_training_example(self, bio_labels: List[str], sequence_length: int, 
                           evidence_id: str = None) -> None:
        """Add training example statistics"""
        has_evidence = any(label != 'O' for label in bio_labels)
        self.training_tracker.track_training_example(
            bio_labels, sequence_length, evidence_id, has_evidence
        )
        self.processing_collector.increment_training_examples()
    
    def add_triplet_pair(self, dx_code: str) -> None:
        """Add triplet pair statistics"""
        self.triplet_collector.add_triplet_pair(dx_code)
    
    def record_evidence_seen(self, evidence_id: str) -> None:
        """Record evidence as seen"""
        self.coverage_collector.record_evidence_seen(evidence_id)
    
    def record_evidence_mapped(self, evidence_id: str) -> None:
        """Record evidence as mapped"""
        self.coverage_collector.record_evidence_mapped(evidence_id)
    
    def increment_charts_processed(self) -> None:
        """Increment charts processed"""
        self.processing_collector.increment_charts_processed()
    
    def merge_worker_stats(self, worker_stats: Dict) -> None:
        """Merge worker statistics"""
        self.worker_aggregator.merge_worker_stats(worker_stats)
    
    def print_summary(self) -> None:
        """Print comprehensive summary"""
        summary_data = self.summary_generator.generate_summary_data(
            self.processing_collector.get_stats(),
            self.bio_collector.get_stats(),
            self.sequence_collector.get_stats(),
            self.coverage_collector.get_stats(),
            self.triplet_collector.get_stats()
        )
        self.reporter.print_comprehensive_summary(summary_data)
    
    def export_summary(self, filepath: str) -> None:
        """Export summary to JSON"""
        summary_data = self.summary_generator.generate_summary_data(
            self.processing_collector.get_stats(),
            self.bio_collector.get_stats(),
            self.sequence_collector.get_stats(),
            self.coverage_collector.get_stats(),
            self.triplet_collector.get_stats()
        )
        self.reporter.export_summary_json(summary_data, filepath)
    
    def get_worker_serializable_stats(self) -> Dict:
        """Get statistics in format suitable for worker serialization"""
        processing_stats = self.processing_collector.get_stats()
        bio_stats = self.bio_collector.get_stats()
        sequence_stats = self.sequence_collector.get_stats()
        coverage_stats = self.coverage_collector.get_stats()
        triplet_stats = self.triplet_collector.get_stats()
        
        return {
            'charts_processed': processing_stats.charts_processed,
            'training_examples': processing_stats.training_examples,
            'bio_labels': bio_stats.labels,
            'sequence_lengths': sequence_stats.sequence_lengths,
            'sequences_too_long': sequence_stats.sequences_too_long,
            'unique_evidence_seen': list(coverage_stats.unique_evidence_seen),  # Convert to list
            'unique_evidence_mapped': list(coverage_stats.unique_evidence_mapped),  # Convert to list
            'triplet_pairs': triplet_stats.triplet_pairs,
            'unique_dx_codes': list(triplet_stats.unique_dx_codes)  # Convert to list
        }
