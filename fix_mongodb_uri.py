#!/usr/bin/env python3
"""
MongoDB URI Validator and Fixer
Validates and tests MongoDB connections before saving
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from pymongo import MongoClient
from pymongo.errors import PyMongoError

def test_connection(uri):
    """Test if MongoDB URI is valid"""
    try:
        client = MongoClient(uri, serverSelectionTimeoutMS=5000)
        client.admin.command("ping")
        return True, "✅ Connection successful!"
    except Exception as e:
        return False, f"❌ {str(e)}"

def main():
    print("=" * 80)
    print("MongoDB URI Validator")
    print("=" * 80)
    print()
    
    print("📋 How to get your MongoDB Connection String:")
    print()
    print("  1. Go to: https://cloud.mongodb.com")
    print("  2. Log in with your credentials")
    print("  3. Click 'Cluster0'")
    print("  4. Click the 'Connect' button")
    print("  5. Select 'Drivers' (not Visual Studio Code)")
    print("  6. Copy the Python connection string")
    print("  7. Replace username and password in the string")
    print()
    print("  The string should look like:")
    print('  mongodb+srv://<USERNAME>:<PASSWORD>@cluster0.xxxxx.mongodb.net/')
    print()
    
    user_uri = input("➡️  Paste your MongoDB connection string here: ").strip()
    
    if not user_uri or "mongodb" not in user_uri:
        print("\n❌ Invalid input. String must start with 'mongodb'")
        return
    
    print("\n🧪 Testing connection...")
    success, message = test_connection(user_uri)
    print(message)
    
    if success:
        print("\n✅ Connection successful! Updating .env file...")
        
        env_file = Path(".env")
        
        if env_file.exists():
            with open(env_file, "r") as f:
                content = f.read()
            
            # Replace or add MONGODB_URI
            if "MONGODB_URI=" in content:
                lines = content.split("\n")
                for i, line in enumerate(lines):
                    if line.startswith("MONGODB_URI="):
                        lines[i] = f"MONGODB_URI={user_uri}"
                content = "\n".join(lines)
            else:
                content = f"MONGODB_URI={user_uri}\n" + content
            
            with open(env_file, "w") as f:
                f.write(content)
            
            print("✅ .env file updated!")
            print("\n🔄 Your application will now:")
            print("   ✅ Store violation records in MongoDB")
            print("   ✅ Keep history even after reload")
            print("   ✅ Display data in History page")
            print("\n💡 Next step: Restart your application for changes to take effect")

if __name__ == "__main__":
    main()
