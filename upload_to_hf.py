from huggingface_hub import create_repo, upload_folder

# Apna username aur model ka naam yahan hai
repo_id = "Dhruvnimesh/glm-5.3-flash-25m-from-scratch"

# Checkpoint ka path (confirm kar lena ki ye folder exist karta hai)
folder_path = "runs/pretrain-400/checkpoint-0400"

print(f"🚀 Uploading {folder_path} to {repo_id}...")

# 1. Repo banao (agar pehle se hai toh skip ho jayega)
create_repo(repo_id, repo_type="model", exist_ok=True)

# 2. Files upload karo
upload_folder(
    folder_path=folder_path,
    repo_id=repo_id,
    commit_message="Initial upload: 25.7M MoE model trained from scratch"
)

print(f"✅ Upload successful! Check your model here: https://huggingface.co/{repo_id}")