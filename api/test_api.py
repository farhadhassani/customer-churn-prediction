"""
Test script for Customer Churn Prediction API
"""

import requests
import json
import time

API_URL = "http://localhost:5000"

def test_health_check():
    """Test health check endpoint"""
    print("Testing health check...")
    try:
        response = requests.get(f"{API_URL}/")
        print(f"Status: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        return response.status_code == 200
    except requests.exceptions.ConnectionError:
        print("[ERROR] API server is not running. Please start it with: python run_api.py")
        return False

def test_predict():
    """Test churn prediction endpoint"""
    print("\nTesting churn prediction...")
    
    test_customer = {
        "CreditScore": 600,
        "Geography": "France",
        "Gender": "Male",
        "Age": 45,
        "Tenure": 5,
        "Balance": 10000,
        "NumOfProducts": 2,
        "HasCrCard": 1,
        "IsActiveMember": 0,  # Inactive - higher churn risk
        "EstimatedSalary": 50000
    }
    
    try:
        response = requests.post(
            f"{API_URL}/predict",
            json=test_customer,
            headers={"Content-Type": "application/json"}
        )
        print(f"Status: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print(f"Response: {json.dumps(result, indent=2)}")
            print(f"\nChurn Probability: {result['churn_probability']:.2%}")
            print(f"Risk Level: {result['risk_level']}")
            print(f"Intervention: {result['retention_recommendations']['intervention_urgency']}")
        else:
            print(f"Error: {response.text}")
        return response.status_code == 200
    except requests.exceptions.ConnectionError:
        print("[ERROR] API server is not running")
        return False

def test_batch_predict():
    """Test batch prediction endpoint"""
    print("\nTesting batch prediction...")
    
    test_customers = {
        "customers": [
            {
                "CreditScore": 500,
                "Geography": "Germany",
                "Gender": "Female",
                "Age": 55,
                "Tenure": 2,
                "Balance": 5000,
                "NumOfProducts": 1,
                "HasCrCard": 1,
                "IsActiveMember": 0,
                "EstimatedSalary": 40000
            },
            {
                "CreditScore": 750,
                "Geography": "Spain",
                "Gender": "Male",
                "Age": 35,
                "Tenure": 8,
                "Balance": 50000,
                "NumOfProducts": 3,
                "HasCrCard": 1,
                "IsActiveMember": 1,
                "EstimatedSalary": 80000
            }
        ]
    }
    
    try:
        response = requests.post(
            f"{API_URL}/predict_batch",
            json=test_customers,
            headers={"Content-Type": "application/json"}
        )
        print(f"Status: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print(f"Response: {json.dumps(result, indent=2)}")
            for i, pred in enumerate(result['predictions']):
                print(f"\nCustomer {i+1}:")
                print(f"  Churn Probability: {pred['churn_probability']:.2%}")
                print(f"  Risk Level: {pred['risk_level']}")
        else:
            print(f"Error: {response.text}")
        return response.status_code == 200
    except requests.exceptions.ConnectionError:
        print("[ERROR] API server is not running")
        return False

def main():
    """Run all API tests"""
    print("="*60)
    print("Customer Churn Prediction API - Test Suite")
    print("="*60)
    
    # Wait a moment for server to be ready
    time.sleep(1)
    
    results = []
    results.append(("Health Check", test_health_check()))
    results.append(("Single Prediction", test_predict()))
    results.append(("Batch Prediction", test_batch_predict()))
    
    print("\n" + "="*60)
    print("Test Results Summary")
    print("="*60)
    for test_name, passed in results:
        status = "[PASS]" if passed else "[FAIL]"
        print(f"{status} {test_name}")
    
    all_passed = all(result[1] for result in results)
    if all_passed:
        print("\n[OK] All tests passed!")
    else:
        print("\n[WARNING] Some tests failed. Make sure the API server is running.")

if __name__ == "__main__":
    main()

