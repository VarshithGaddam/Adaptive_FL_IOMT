"""
Comprehensive Testing Script for All Components
Tests each module individually to ensure proper functionality
"""

import torch
import numpy as np
from medical_cnn import MedicalCNN
from local_train import get_medmnist_loader, get_sensor_loader, train_local_model
from grouping import AdaptiveGrouper
from aggregator import FairnessAwareAggregator
from fedprox_optimizer import FedProxOptimizer, create_fedprox_optimizer
from fedbn_model import FedBNWrapper
from maml_personalization import MAMLPersonalizer
from gradcam_explainer import GradCAMExplainer, get_target_layer_for_model

def test_medical_cnn():
    """Test Medical CNN architecture."""
    print("\n" + "=" * 70)
    print("TEST 1: Medical CNN Architecture")
    print("=" * 70)
    
    try:
        # Test image model
        img_model = MedicalCNN(input_channels=3, num_classes=10, is_sensor=False)
        test_img = torch.randn(4, 3, 28, 28)
        output_img = img_model(test_img)
        assert output_img.shape == (4, 10), f"Expected (4, 10), got {output_img.shape}"
        print("✓ Image model: PASSED")
        
        # Test sensor model
        sensor_model = MedicalCNN(input_channels=1, num_classes=6, is_sensor=True)
        test_sensor = torch.randn(4, 1, 561)
        output_sensor = sensor_model(test_sensor)
        assert output_sensor.shape == (4, 6), f"Expected (4, 6), got {output_sensor.shape}"
        print("✓ Sensor model: PASSED")
        
        return True
    except Exception as e:
        print(f"✗ Medical CNN test FAILED: {e}")
        return False


def test_data_loaders():
    """Test data loading functionality."""
    print("\n" + "=" * 70)
    print("TEST 2: Data Loaders")
    print("=" * 70)
    
    try:
        # Test MedMNIST loader
        img_loader = get_medmnist_loader(hospital_id=0, batch_size=16)
        img_batch, img_labels = next(iter(img_loader))
        assert img_batch.shape[0] == 16, f"Expected batch size 16, got {img_batch.shape[0]}"
        print(f"✓ MedMNIST loader: PASSED (batch shape: {img_batch.shape})")
        
        # Test sensor loader
        sensor_loader = get_sensor_loader(hospital_id=0, batch_size=16)
        sensor_batch, sensor_labels = next(iter(sensor_loader))
        assert sensor_batch.shape == (16, 1, 561), f"Expected (16, 1, 561), got {sensor_batch.shape}"
        print(f"✓ Sensor loader: PASSED (batch shape: {sensor_batch.shape})")
        
        return True
    except Exception as e:
        print(f"✗ Data loader test FAILED: {e}")
        return False


def test_fedprox_optimizer():
    """Test FedProx optimizer."""
    print("\n" + "=" * 70)
    print("TEST 3: FedProx Optimizer")
    print("=" * 70)
    
    try:
        model = MedicalCNN(input_channels=3, num_classes=10, is_sensor=False)
        global_model = MedicalCNN(input_channels=3, num_classes=10, is_sensor=False)
        
        optimizer = create_fedprox_optimizer(model, global_model, lr=0.01, mu=0.01)
        
        # Test optimization step
        test_input = torch.randn(4, 3, 28, 28)
        test_target = torch.randint(0, 10, (4,))
        
        output = model(test_input)
        loss = torch.nn.functional.cross_entropy(output, test_target)
        loss.backward()
        
        global_params = [p.data.clone() for p in global_model.parameters()]
        optimizer.step(global_params)
        
        print("✓ FedProx optimizer: PASSED")
        return True
    except Exception as e:
        print(f"✗ FedProx optimizer test FAILED: {e}")
        return False


def test_fedbn():
    """Test FedBN functionality."""
    print("\n" + "=" * 70)
    print("TEST 4: FedBN (Federated Batch Normalization)")
    print("=" * 70)
    
    try:
        model = MedicalCNN(input_channels=3, num_classes=10, is_sensor=False)
        
        # Get aggregatable parameters
        agg_params = FedBNWrapper.get_aggregatable_params(model)
        bn_params = FedBNWrapper.get_bn_params(model)
        
        print(f"  Aggregatable parameters: {len(agg_params)}")
        print(f"  BN parameters (kept local): {len(bn_params)}")
        
        # Test aggregation
        client_models = [model.state_dict() for _ in range(3)]
        trust_scores = {0: 0.9, 1: 0.85, 2: 0.95}
        
        aggregated = FedBNWrapper.aggregate_fedbn(client_models, trust_scores)
        
        print("✓ FedBN: PASSED")
        return True
    except Exception as e:
        print(f"✗ FedBN test FAILED: {e}")
        return False


def test_maml():
    """Test MAML personalization."""
    print("\n" + "=" * 70)
    print("TEST 5: MAML Personalization")
    print("=" * 70)
    
    try:
        model = MedicalCNN(input_channels=3, num_classes=10, is_sensor=False)
        maml = MAMLPersonalizer(model, inner_lr=0.01, outer_lr=0.001, num_inner_steps=3)
        
        # Get test data
        loader = get_medmnist_loader(hospital_id=0, batch_size=16)
        
        # Test personalization
        personalized_model = maml.personalize(loader, num_steps=2)
        
        # Evaluate
        accuracy = maml.evaluate_personalization(loader, personalized_model)
        
        print(f"  Personalized model accuracy: {accuracy:.4f}")
        print("✓ MAML: PASSED")
        return True
    except Exception as e:
        print(f"✗ MAML test FAILED: {e}")
        return False


def test_gradcam():
    """Test Grad-CAM explainability."""
    print("\n" + "=" * 70)
    print("TEST 6: Grad-CAM Explainability")
    print("=" * 70)
    
    try:
        model = MedicalCNN(input_channels=3, num_classes=10, is_sensor=False)
        model.eval()
        
        # Get target layer
        target_layer = get_target_layer_for_model(model, is_sensor=False)
        print(f"  Target layer: {target_layer}")
        
        # Initialize Grad-CAM
        explainer = GradCAMExplainer(model, target_layer)
        
        # Generate CAM
        test_input = torch.randn(1, 3, 28, 28)
        cam = explainer.generate_cam(test_input)
        
        assert cam.shape == (7, 7), f"Expected (7, 7), got {cam.shape}"
        assert cam.min() >= 0 and cam.max() <= 1, "CAM values should be normalized [0, 1]"
        
        print(f"  CAM shape: {cam.shape}")
        print(f"  CAM range: [{cam.min():.4f}, {cam.max():.4f}]")
        print("✓ Grad-CAM: PASSED")
        return True
    except Exception as e:
        print(f"✗ Grad-CAM test FAILED: {e}")
        return False


def test_adaptive_grouping():
    """Test adaptive grouping with differential privacy."""
    print("\n" + "=" * 70)
    print("TEST 7: Adaptive Grouping with Differential Privacy")
    print("=" * 70)
    
    try:
        grouper = AdaptiveGrouper(num_groups=3, dp_noise_level=0.01)
        
        # Create dummy client updates
        model = MedicalCNN(input_channels=3, num_classes=10, is_sensor=False)
        local_updates = {i: model.state_dict() for i in range(8)}
        
        # Update trust scores
        for cid in range(8):
            accuracy = 0.9 if cid != 7 else 0.7  # Client 7 is faulty
            grouper.update_trust_score(cid, accuracy)
        
        # Perform grouping
        groups = grouper.perform_grouping(local_updates)
        
        print(f"  Number of groups: {len(groups)}")
        for group_id, members in groups.items():
            avg_trust = np.mean([grouper.client_trust_scores[cid] for cid in members])
            print(f"  Group {group_id}: {members} (Avg Trust: {avg_trust:.4f})")
        
        print("✓ Adaptive Grouping: PASSED")
        return True
    except Exception as e:
        print(f"✗ Adaptive Grouping test FAILED: {e}")
        return False


def test_aggregation():
    """Test trust-aware aggregation."""
    print("\n" + "=" * 70)
    print("TEST 8: Trust-Aware Aggregation")
    print("=" * 70)
    
    try:
        global_model = MedicalCNN(input_channels=3, num_classes=10, is_sensor=False)
        aggregator = FairnessAwareAggregator(global_model, use_fedbn=True)
        
        # Create dummy updates
        local_updates = {i: global_model.state_dict() for i in range(4)}
        trust_scores = {0: 0.95, 1: 0.90, 2: 0.85, 3: 0.75}
        
        # Test standard aggregation
        aggregated = aggregator.aggregate(local_updates, trust_scores)
        print("  ✓ Standard aggregation")
        
        # Test fairness-constrained aggregation
        fair_aggregated = aggregator.aggregate_with_fairness_constraint(
            local_updates, trust_scores, fairness_threshold=0.15
        )
        print("  ✓ Fairness-constrained aggregation")
        
        print("✓ Aggregation: PASSED")
        return True
    except Exception as e:
        print(f"✗ Aggregation test FAILED: {e}")
        return False


def test_local_training():
    """Test local training with FedProx."""
    print("\n" + "=" * 70)
    print("TEST 9: Local Training with FedProx")
    print("=" * 70)
    
    try:
        model = MedicalCNN(input_channels=3, num_classes=10, is_sensor=False)
        global_model = MedicalCNN(input_channels=3, num_classes=10, is_sensor=False)
        
        loader = get_medmnist_loader(hospital_id=0, batch_size=16)
        
        # Train with FedProx
        weights = train_local_model(
            model, loader, epochs=1,
            global_model=global_model,
            use_fedprox=True, mu=0.01
        )
        
        assert isinstance(weights, dict), "Should return state dict"
        print(f"  Trained model parameters: {len(weights)}")
        print("✓ Local Training: PASSED")
        return True
    except Exception as e:
        print(f"✗ Local Training test FAILED: {e}")
        return False


def run_all_tests():
    """Run all component tests."""
    print("\n" + "=" * 70)
    print("COMPREHENSIVE COMPONENT TESTING")
    print("Testing all modules of Adaptive FL IoMT Framework")
    print("=" * 70)
    
    tests = [
        ("Medical CNN Architecture", test_medical_cnn),
        ("Data Loaders", test_data_loaders),
        ("FedProx Optimizer", test_fedprox_optimizer),
        ("FedBN", test_fedbn),
        ("MAML Personalization", test_maml),
        ("Grad-CAM Explainability", test_gradcam),
        ("Adaptive Grouping", test_adaptive_grouping),
        ("Trust-Aware Aggregation", test_aggregation),
        ("Local Training", test_local_training),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n✗ {test_name} CRASHED: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✓ PASSED" if result else "✗ FAILED"
        print(f"{test_name:<35} {status}")
    
    print("\n" + "=" * 70)
    print(f"TOTAL: {passed}/{total} tests passed ({passed/total*100:.1f}%)")
    print("=" * 70)
    
    if passed == total:
        print("\n🎉 All tests passed! System is ready for deployment.")
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please review the errors above.")
    
    return passed == total


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)
