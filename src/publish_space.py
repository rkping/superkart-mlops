"""Push the exact promoted app and model to the designated public Space."""
import os
from huggingface_hub import HfApi

if __name__ == "__main__":
    api = HfApi(token=os.environ["HF_TOKEN"])
    space = os.environ["HF_SPACE_ID"]
    api.create_repo(space, repo_type="space", space_sdk="docker", private=False, exist_ok=True)
    if api.repo_info(space, repo_type="space").private:
        raise ValueError("Designated Space is private. Select a public project Space.")
    api.upload_folder(repo_id=space, repo_type="space", folder_path=".",
                      allow_patterns=["app.py", "models/*", "requirements.txt", "README.md", "Dockerfile"])
    print(f"Uploaded to https://huggingface.co/spaces/{space}")
