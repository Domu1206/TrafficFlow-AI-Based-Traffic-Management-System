#!/usr/bin/env python3
"""Test MongoDB connection and verify data storage"""

from pathlib import Path
from src.config import Settings
from src.database import ViolationRepository

def test_mongodb_connection():
    """Test MongoDB connection and basic operations"""
    print("=" * 60)
    print("MONGODB CONNECTION TEST")
    print("=" * 60)
    
    settings = Settings()
    print(f"\n1. MongoDB URI: {settings.mongodb_uri[:50]}..." if settings.mongodb_uri else "❌ No MongoDB URI configured")
    print(f"   Database: {settings.mongodb_db}")
    print(f"   Collection: {settings.mongodb_collection}")
    
    # Initialize repository
    repo = ViolationRepository(settings)
    
    if not repo.enabled:
        print("\n❌ MongoDB is DISABLED or CONNECTION FAILED")
        print("   This could be due to:")
        print("   - Invalid connection string")
        print("   - Network connectivity issues")
        print("   - MongoDB Atlas whitelist not including your IP")
        return False
    
    print("\n✅ MongoDB connection SUCCESSFUL")
    
    # Check existing data
    print("\n2. Checking existing records in MongoDB...")
    all_records = repo.recent(limit=1000)
    print(f"   Total records found: {len(all_records)}")
    
    if all_records:
        print("\n3. Sample records:")
        for i, record in enumerate(all_records[:3], 1):
            print(f"\n   Record {i}:")
            print(f"   - Type: {record.get('violation_type')}")
            print(f"   - Vehicle ID: {record.get('vehicle_id')}")
            print(f"   - Speed: {record.get('speed')}")
            print(f"   - Plate: {record.get('plate_number')}")
            print(f"   - Timestamp: {record.get('timestamp')}")
            print(f"   - Evidence: {Path(str(record.get('snapshot_path', ''))).name}")
    else:
        print("\n   ⚠️  No records found in MongoDB collection")
        print("   Data may not be saving to the database")
    
    # Test insert
    print("\n4. Testing data insertion...")
    test_record = {
        "violation_type": "TEST_OVERSPEED",
        "vehicle_id": 9999,
        "speed": 85.5,
        "plate_number": "TEST_PLATE",
        "timestamp": "2026-03-17 10:30:00",
        "snapshot_path": "/outputs/test.jpg",
        "speed_engine_version": "v2_hybrid_gate",
    }
    
    try:
        repo.insert(test_record)
        print("   ✅ Test record insertion successful")
        
        # Verify it was inserted
        recent = repo.recent(limit=1)
        if recent and recent[0].get("vehicle_id") == 9999:
            print("   ✅ Test record verified in database")
        else:
            print("   ⚠️  Test record not found in recent query")
    except Exception as e:
        print(f"   ❌ Insertion failed: {e}")
    
    print("\n" + "=" * 60)
    print("TEST COMPLETE")
    print("=" * 60)
    return repo.enabled

if __name__ == "__main__":
    success = test_mongodb_connection()
    exit(0 if success else 1)
