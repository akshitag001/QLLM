import subprocess, sys

def run():
    packages = [
        "torch==2.6.0",
        "torchvision==0.21.0",
        "torchaudio==2.6.0",
        "transformers==4.41.0",
        "sentence-transformers==2.5.1",
        "numpy==2.4.4",
        "pandas",
        "streamlit",
        "tiktoken",
        "google-generativeai",
        "pyTigerGraph",
    ]
    # Use --upgrade --force-reinstall to make sure versions match exactly
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "--force-reinstall"] + packages)

if __name__ == "__main__":
    run()
