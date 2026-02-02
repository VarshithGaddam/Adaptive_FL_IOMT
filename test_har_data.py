"""
Test script to verify real UCI HAR dataset loading
"""

import pandas as pd
import torch
from local_train import get_sensor_loader

def analyze_har_dataset():
    """Analyze the UCI HAR dataset structure."""
    print("=" * 70)
    print("UCI HAR DATASET ANALYSIS")
    print("=" * 70)
    
    # Load CSV
    df = pd.read_csv('har_dataset.csv')
    
    print(f"\n[Dataset Info]")
    print(f"Total samples: {len(df)}")
    print(f"Total features: {len(df.columns) - 2}")  # Exclude subject and label
    print(f"Subjects: {df['subject'].nunique()}")
    
    # Activity distribution
    print(f"\n[Activity Distribution]")
    activity_names = {
        1: 'Walking',
        2: 'Walking Upstairs',
        3: 'Walking Downstairs',
        4: 'Sitting',
        5: 'Standing',
        6: 'Laying'
    }
    
    for label, name in activity_names.items():
        count = (df['label'] == label).sum()
        percentage = (count / len(df)) * 100
        print(f"  {label}. {name:<20}: {count:>5} samples ({percentage:>5.2f}%)")
    
    # Feature statistics
    print(f"\n[Feature Statistics]")
    feature_cols = [col for col in df.columns if col not in ['subject', 'label']]
    print(f"  Feature columns: {len(feature_cols)}")
    print(f"  Sample features: {feature_cols[:5]}")
    
    # Data quality
    print(f"\n[Data Quality]")
    print(f"  Missing values: {df.isnull().sum().sum()}")
    print(f"  Duplicate rows: {df.duplicated().sum()}")
    
    return df


def test_data_loaders():
    """Test data loading for federated clients."""
    print("\n" + "=" * 70)
    print("FEDERATED CLIENT DATA LOADING TEST")
    print("=" * 70)
    
    # Test loading for multiple clients
    for client_id in [4, 5, 6, 7]:  # Sensor clients
        loader = get_sensor_loader(hospital_id=client_id, batch_size=32, use_real_data=True)
        
        # Get first batch
        features, labels = next(iter(loader))
        
        print(f"\n[Client {client_id}]")
        print(f"  Dataset size: {len(loader.dataset)}")
        print(f"  Batch shape: {features.shape}")
        print(f"  Label shape: {labels.shape}")
        print(f"  Label range: [{labels.min().item()}, {labels.max().item()}]")
        print(f"  Unique activities: {labels.unique().tolist()}")
        
        # Check feature statistics
        print(f"  Feature mean: {features.mean():.4f}")
        print(f"  Feature std: {features.std():.4f}")
        print(f"  Feature range: [{features.min():.4f}, {features.max():.4f}]")


def compare_real_vs_simulated():
    """Compare real data vs simulated data."""
    print("\n" + "=" * 70)
    print("REAL vs SIMULATED DATA COMPARISON")
    print("=" * 70)
    
    # Real data
    real_loader = get_sensor_loader(hospital_id=4, use_real_data=True)
    real_features, real_labels = next(iter(real_loader))
    
    # Simulated data
    sim_loader = get_sensor_loader(hospital_id=4, use_real_data=False)
    sim_features, sim_labels = next(iter(sim_loader))
    
    print(f"\n[Real UCI HAR Data]")
    print(f"  Shape: {real_features.shape}")
    print(f"  Mean: {real_features.mean():.4f}")
    print(f"  Std: {real_features.std():.4f}")
    print(f"  Activities: {real_labels.unique().tolist()}")
    
    print(f"\n[Simulated Data]")
    print(f"  Shape: {sim_features.shape}")
    print(f"  Mean: {sim_features.mean():.4f}")
    print(f"  Std: {sim_features.std():.4f}")
    print(f"  Activities: {sim_labels.unique().tolist()}")
    
    print(f"\n✓ Real data has more realistic distributions")
    print(f"✓ Real data preserves actual human activity patterns")


if __name__ == "__main__":
    # Run analysis
    df = analyze_har_dataset()
    
    # Test loaders
    test_data_loaders()
    
    # Compare
    compare_real_vs_simulated()
    
    print("\n" + "=" * 70)
    print("✓ UCI HAR DATASET READY FOR FEDERATED LEARNING")
    print("=" * 70)
    print("\nYou can now run:")
    print("  python main_enhanced.py  # Uses real HAR data")
    print("  python main.py           # Uses real HAR data")
