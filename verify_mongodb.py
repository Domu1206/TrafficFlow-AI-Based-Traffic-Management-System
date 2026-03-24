#!/usr/bin/env python3
"""
MongoDB Verification Script
Checks MongoDB connectivity and displays stored violation records
"""

from datetime import datetime
from pathlib import Path
from pymongo import MongoClient
from pymongo.errors import PyMongoError
import json
import os
from dotenv import load_dotenv


def main():
    # Load environment variables
    load_dotenv()
    
    mongodb_uri = os.getenv("MONGODB_URI")
    mongodb_db = os.getenv("MONGODB_DB", "Traffic_management")
    mongodb_collection = os.getenv("MONGODB_COLLECTION", "violations")
    
    print("=" * 70)
    print("MongoDB Verification Script")
    print("=" * 70)
    print()
    
    if not mongodb_uri:
        print("❌ MONGODB_URI not found in .env file")
        print("   Add MONGODB_URI to your .env file to enable MongoDB storage")
        return
    
    print(f"Database: {mongodb_db}")
    print(f"Collection: {mongodb_collection}")
    print()
    
    try:
        print("🔗 Connecting to MongoDB...")
        client = MongoClient(mongodb_uri, serverSelectionTimeoutMS=5000)
        
        # Test connection
        client.admin.command("ping")
        print("✅ Connection successful!")
        print()
        
        db = client[mongodb_db]
        collection = db[mongodb_collection]
        
        # Get collection stats
        doc_count = collection.count_documents({})
        print(f"📊 Total violation records in MongoDB: {doc_count}")
        print()
        
        if doc_count == 0:
            print("ℹ️  No violations found yet. Records will be stored as violations are detected.")
        else:
            print("🔍 Recent 5 violations:")
            print("-" * 70)
            
            # Get recent records
            recent_records = list(
                collection.find({})
                .sort("timestamp", -1)
                .limit(5)
            )
            
            for idx, record in enumerate(recent_records, 1):
                print(f"\n{idx}. Violation Record")
                print(f"   Type: {record.get('violation_type', 'N/A')}")
                print(f"   Speed: {record.get('speed', 'N/A')} km/h")
                print(f"   Plate: {record.get('plate_number', 'UNREADABLE')}")
                print(f"   Timestamp: {record.get('timestamp', 'N/A')}")
                print(f"   Evidence: {Path(record.get('snapshot_path', '')).name if record.get('snapshot_path') else 'N/A'}")
                print(f"   Created: {record.get('created_at', 'N/A')}")
        
        print()
        print("=" * 70)
        print("✅ MongoDB is properly configured and connected!")
        print("=" * 70)
        print()
        print("Data Flow:")
        print("  1. Video/Image uploaded → Processed by pipeline")
        print("  2. Violations detected → Stored in MongoDB (no images in DB)")
        print("  3. Evidence images → Saved to disk (evidence/ folder)")
        print("  4. History page → Fetches records from MongoDB")
        print("  5. Images displayed → Loaded from local filesystem")
        print()
        
    except PyMongoError as e:
        print(f"❌ MongoDB connection failed: {e}")
        print("\nTroubleshooting:")
        print("  • Check your internet connection")
        print("  • Verify MONGODB_URI in .env file")
        print("  • Check MongoDB Atlas cluster status")
        print("  • Ensure IP whitelist includes your computer")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")


if __name__ == "__main__":
    main()
