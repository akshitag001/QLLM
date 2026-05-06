import os
import time
import requests
from pyTigerGraph import TigerGraphConnection

def ingest():
    host = "http://localhost"
    username = "tigergraph"
    password = "tigergraph"
    graphname = "MyGraph"

    print(f"Connecting to TigerGraph at {host}...")
    conn = TigerGraphConnection(
        host=host,
        username=username,
        password=password,
        restppPort="9000",
        gsPort="14240"
    )
    conn.graphname = graphname
    conn.ai.configureGraphRAGHost("http://localhost:8000")

    data_file_in_container = "/code/configs/quantum_papers.jsonl"
    
    print(f"Creating document ingest metadata...")
    try:
        res = conn.ai.createDocumentIngest(
            data_source="local",
            data_source_config={"data_path": data_file_in_container},
            file_format="json",
        )
        print(f"Metadata created: {res}")
        
        # Now call the ingest endpoint with the metadata
        from requests.auth import HTTPBasicAuth
        auth = HTTPBasicAuth(username, password)
        url = f"http://localhost:8000/{graphname}/graphrag/ingest"
        payload = {
            "load_job_id": res["load_job_id"],
            "data_source_id": res["data_source_id"],
            "file_path": res["data_path"]
        }
        print(f"Triggering ingest with payload: {payload}")
        response = requests.post(url, json=payload, auth=auth)
        print(f"GraphRAG Ingest Response: {response.status_code}")
        print(response.json())
        
        if response.status_code == 200:
            print("Ingestion job triggered successfully.")
            
            # 3. Update consistency
            print("Triggering graph extraction (consistency update)...")
            url_update = f"http://localhost:8000/{graphname}/graphrag/update"
            response_update = requests.post(url_update, auth=auth)
            print(f"Update Response: {response_update.status_code}")
            print(response_update.json())
            print("All done!")
        else:
            print("Ingestion failed.")
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    ingest()
