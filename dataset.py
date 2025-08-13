import kagglehub

# Download latest version
path = kagglehub.dataset_download("adilshamim8/people-detection")

print("Path to dataset files:", path)