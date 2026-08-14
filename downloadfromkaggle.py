import kagglehub
import os

os.environ['KAGGLE_API_TOKEN'] = 'KGAT_9d4d8d86b6028ca8c953df5cd67c036d'
# Download latest version
path = kagglehub.competition_download('cs-3780-5780-spring-2026-all-about-birds')

print("Path to competition files:", path)