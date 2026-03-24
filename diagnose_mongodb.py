#!/usr/bin/env python3
"""
MongoDB Connection Diagnostic Tool
Identifies why MongoDB is not connecting
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from pymongo import MongoClient
from pymongo.errors import PyMongoError, ServerSelectionTimeoutError, OperationFailure
import socket
import requests

def is_internet_working():
    try:
        requests.get("https://www.google.com", timeout=3)
        return True
    except:
        return False

def check_mongodb_atlas_access():
    """Check if MongoDB Atlas is accessible"""
    try:
        socket.create_connection(("cluster0.xrvvalx.mongodb.net", 27017), timeout=3)
        return True
    except:
        return False

def main():
    load_dotenv()
    
    print("=" * 80)
    print("MongoDB Connection Diagnostic")
    print("=" * 80)
    print()
    
    # Check internet
    print("1️⃣  Checking internet connection...")
    if is_internet_working():
        print("   ✅ Internet is working")
    else:
        print("   ❌ No internet connection. MongoDB Atlas requires internet access.")
        return
    print()
    
    # Check MongoDB Atlas access
    print("2️⃣  Checking MongoDB Atlas accessibility...")
    if check_mongodb_atlas_access():
        print("   ✅ MongoDB Atlas server is accessible")
    else:
        print("   ⚠️  MongoDB Atlas server may not be accessible (this could be a firewall/network issue)")
    print()
    
    # Check environment variables
    print("3️⃣  Checking environment variables...")
    mongodb_uri = os.getenv("MONGODB_URI")
    if not mongodb_uri:
        print("   ❌ MONGODB_URI not set in .env")
        return
    
    print(f"   ✅ MONGODB_URI found")
    print(f"   Database: {os.getenv('MONGODB_DB', 'Traffic_management')}")
    print(f"   Collection: {os.getenv('MONGODB_COLLECTION', 'violations')}")
    print()
    
    # Parse credentials from URI
    print("4️⃣  Parsing MongoDB credentials...")
    try:
        # Extract username and host from URI
        if "@" in mongodb_uri:
            auth_part = mongodb_uri.split("://")[1].split("@")[0]
            username = auth_part.split(":")[0]
            password = auth_part.split(":")[1] if ":" in auth_part else ""
            host_part = mongodb_uri.split("@")[1].split("/")[0]
            
            # Extract database name from path or query string
            remaining = mongodb_uri.split("@")[1]
            if "/" in remaining:
                db_name = remaining.split("/")[1].split("?")[0]
            else:
                db_name = "admin"
            
            print(f"   ✅ Parsed successfully")
            print(f"      Username: {username}")
            print(f"      Password: {'*' * len(password) if password else 'EMPTY'}")
            print(f"      Host: {host_part}")
            print(f"      Database: {db_name}")
        else:
            print("   ❌ Invalid MongoDB URI format")
            return
    except Exception as e:
        print(f"   ❌ Error parsing URI: {e}")
        return
    print()
    
    # Test connection
    print("5️⃣  Testing MongoDB connection...")
    try:
        client = MongoClient(mongodb_uri, serverSelectionTimeoutMS=5000)
        client.admin.command("ping")
        print("   ✅ MongoDB connection successful!")
        print()
        
        # Check database and collection
        print("6️⃣  Checking database and collection...")
        db = client[os.getenv("MONGODB_DB", "Traffic_management")]
        collection = db[os.getenv("MONGODB_COLLECTION", "violations")]
        
        doc_count = collection.count_documents({})
        print(f"   ✅ Connected to database")
        print(f"   📊 Records in collection: {doc_count}")
        
        if doc_count > 0:
            print()
            print("   🔍 Sample record:")
            sample = collection.find_one({})
            for key, value in sample.items():
                if key != "_id":
                    print(f"      {key}: {value}")
        
    except ServerSelectionTimeoutError:
        print("   ❌ Connection timeout - MongoDB server not responding")
        print("      • Check if MongoDB Atlas cluster is running")
        print("      • Check your internet connection")
        print("      • Check if your IP is whitelisted in MongoDB Atlas")
    except OperationFailure as e:
        print(f"   ❌ Authentication failed: {e}")
        print()
        print("   🔧 FIX STEPS:")
        print("      1. Go to https://cloud.mongodb.com")
        print("      2. Click on 'Cluster0'")
        print("      3. Click 'Connect' button")
        print("      4. Select 'Drivers' tab")
        print("      5. Copy the connection string for Python")
        print("      6. Update MONGODB_URI in .env file")
        print("      7. Make sure 'Traffic_management' database exists")
        print("      8. In 'Network Access', whitelist your IP or use 0.0.0.0/0")
    except PyMongoError as e:
        print(f"   ❌ MongoDB error: {e}")
    except Exception as e:
        print(f"   ❌ Unexpected error: {e}")
    
    print()
    print("=" * 80)

if __name__ == "__main__":
    main()
