#!/usr/bin/env python3
"""
Test script to demonstrate paper graph building and querying.
"""

from pathlib import Path
from paper_graph_models import (
    Paper, Chunk, FrequencyBand, AntennaType, Edge,
    EdgeType, PaperGraph
)
from paper_graph_builder import PaperGraphBuilder, FrequencyBandExtractor


def test_frequency_extractor():
    """Test frequency band extraction."""
    print("\n=== Testing Frequency Extractor ===")
    extractor = FrequencyBandExtractor()
    
    test_texts = [
        "The antenna operates at 500MHz with excellent gain",
        "This design covers 1-10GHz range using Vivaldi elements",
        "X-Band system for microwave applications",
    ]
    
    for text in test_texts:
        freqs = extractor.extract_frequency_bands(text)
        print(f"\nText: {text}")
        for freq, conf in freqs:
            print(f"  → {freq.name} ({freq.min_mhz}-{freq.max_mhz} MHz) [conf: {conf:.2f}]")


def test_antenna_extractor():
    """Test antenna type extraction."""
    print("\n=== Testing Antenna Extractor ===")
    extractor = FrequencyBandExtractor()
    
    test_texts = [
        "A Vivaldi antenna with ridged waveguide feed",
        "Monopole array design for UHF band",
        "Helical spirals arranged in planar arrays",
    ]
    
    for text in test_texts:
        antennas = extractor.extract_antenna_types(text)
        print(f"\nText: {text}")
        for antenna, conf in antennas:
            print(f"  → {antenna.name} [conf: {conf:.2f}]")


def test_graph_crud():
    """Test graph CRUD operations."""
    print("\n=== Testing Graph CRUD ===")
    graph = PaperGraph()
    
    # Add a paper
    paper = Paper(
        id="paper_test001",
        title="Test Paper on Antennas",
        authors=["Sun Hao", "Test Author"],
        year=2023,
        venue="IEEE Transactions",
    )
    graph.add_paper(paper)
    print(f"✓ Added paper: {paper.title}")
    
    # Add chunks
    for i in range(1, 4):
        chunk = Chunk(
            id=f"chunk_test001_p{i:03d}",
            paper_id="paper_test001",
            page_start=i,
            page_end=i,
            text=f"Sample text from page {i}" * 10,
            source=f"Test Paper p{i}",
        )
        graph.add_chunk(chunk)
    print(f"✓ Added 3 chunks")
    
    # Add frequency bands
    freq = FrequencyBand(
        id="freq_500mhz_test",
        name="500MHz",
        min_mhz=500,
        max_mhz=500,
    )
    graph.add_freq_band(freq)
    print(f"✓ Added frequency band: {freq.name}")
    
    # Add antenna types
    antenna = AntennaType(
        id="antenna_vivaldi_test",
        name="Vivaldi",
        aliases=["vivaldi antenna"],
    )
    graph.add_antenna_type(antenna)
    print(f"✓ Added antenna type: {antenna.name}")
    
    # Add edges
    edge = Edge(
        id="edge_test",
        source_id="chunk_test001_p001",
        target_id="freq_500mhz_test",
        edge_type=EdgeType.MENTIONS,
        attributes={"confidence": 0.95},
    )
    graph.add_edge(edge)
    print(f"✓ Added edge: {edge.source_id} --{edge.edge_type}--> {edge.target_id}")
    
    # Query
    print(f"\n→ Graph size: {len(graph.papers)} papers, {len(graph.chunks)} chunks, "
          f"{len(graph.freq_bands)} freqs, {len(graph.antenna_types)} antennas, "
          f"{len(graph.edges)} edges")
    
    # Save to JSON
    output_path = Path("/tmp/test_paper_graph.json")
    graph.save(output_path)
    print(f"✓ Graph saved to {output_path}")
    
    # Load from JSON
    loaded_graph = PaperGraph.load(output_path)
    print(f"✓ Graph loaded: {len(loaded_graph.papers)} papers, {len(loaded_graph.chunks)} chunks")


if __name__ == "__main__":
    print("=" * 60)
    print("Paper Graph Model Test Suite")
    print("=" * 60)
    
    test_frequency_extractor()
    test_antenna_extractor()
    test_graph_crud()
    
    print("\n" + "=" * 60)
    print("All tests completed!")
    print("=" * 60)
